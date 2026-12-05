"""Exploratory validation of drift-resilient scoring & calibration on R46, R47, R44, R32.

Tests multiple training-free, gauge-invariant geometric provenance scores and calibration
strategies directly on the real checkpoints and archived score matrices.
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import torch
from safetensors import safe_open

OUT_DIR = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")
R47 = Path(r"G:\LoRA_相关实验\47_独立随机流与多步复验_20261125")
R44 = Path(r"G:\LoRA_相关实验\44_输出主方向与指纹范围复验_20261123")
R32 = Path(r"G:\LoRA_相关实验\32_隐藏步数随机续训")


def roc_auc_and_fnir(pos_scores: np.ndarray, neg_max_scores: np.ndarray, fpir_targets=(0.01, 0.05)):
    """Compute ROC AUC (query-level: pos vs neg_max) and FNIR@FPIR."""
    # Query-level AUC: probability a positive query score > negative-query max background score
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_max_scores, dtype=np.float64)
    # Mann-Whitney U
    diff = pos[:, None] - neg[None, :]
    auc = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))
    res = {"auc": auc, "pos_median": float(np.median(pos)), "neg_max_median": float(np.median(neg))}
    neg_sorted = np.sort(neg)[::-1]
    n_neg = len(neg_sorted)
    for alpha in fpir_targets:
        # Threshold such that empirical FPIR on neg <= alpha (strict >)
        k = int(math.floor(alpha * n_neg))
        if k == 0:
            tau = float(neg_sorted[0])
        elif k >= n_neg:
            tau = float(neg_sorted[-1] - 1e-12)
        else:
            tau = float(neg_sorted[k - 1])
        fnir = float(np.mean(pos <= tau))
        emp_fpir = float(np.mean(neg > tau))
        res[f"fnir@fpir{int(alpha*100)}"] = fnir
        res[f"emp_fpir@{int(alpha*100)}"] = emp_fpir
    return res


def load_lora_factors(path: Path):
    """Load all 128 LoRA (A, B) tensors in float32."""
    factors = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        mods = [k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")]
        for m in mods:
            a = f.get_tensor(f"{m}.lora_A.weight").float()
            b = f.get_tensor(f"{m}.lora_B.weight").float()
            factors[m] = (a, b)
    return factors


def precompute_module_decomp(path: Path, k_sub: int = 6):
    """Precompute per-module low-rank QR/SVD representation for fast gauge-invariant scoring."""
    decomps = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        mods = [k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")]
        for m in mods:
            a = f.get_tensor(f"{m}.lora_A.weight").float()  # (r, d_in)
            b = f.get_tensor(f"{m}.lora_B.weight").float()  # (d_out, r)
            qa, ra = torch.linalg.qr(a.T)   # qa: (d_in, r), ra: (r, r)
            qb, rb = torch.linalg.qr(b)     # qb: (d_out, r), rb: (r, r)
            core = rb @ ra.T                # (r, r), U = qb @ core @ qa.T
            u, s, vh = torch.linalg.svd(core, full_matrices=False)
            ql = qb @ u[:, :k_sub]          # (d_out, k)
            qr = qa @ vh[:k_sub, :].T       # (d_in, k)
            norm2 = float((s.double() ** 2).sum().item())
            # Also store full orthonormal bases + singular values for exact inner products & projections
            ql_full = qb @ u                # (d_out, r)
            qr_full = qa @ vh.T             # (d_in, r)
            decomps[m] = (ql, qr, ql_full, qr_full, s, norm2)
    return decomps


def score_pair_rich(dq, dp, k_sub: int = 6):
    """Compute a suite of gauge-invariant symmetric & directional geometric scores for (query q, candidate p)."""
    s_cos = 0.0
    s_out = 0.0
    s_in = 0.0
    s_dual = 0.0
    s_ret_ip = 0.0      # <Uq, Up> / ||Up||^2  (linear ancestor retention, asymmetric!)
    s_ret_ip_rev = 0.0  # <Uq, Up> / ||Uq||^2  (reverse direction, for directionality test)
    s_proj_p_in_q = 0.0 # ||(Q_L^q)^T Up Q_R^q||_F^2 / ||Up||_F^2 (asymmetric bilateral containment of p in q)
    s_proj_q_in_p = 0.0 # ||(Q_L^p)^T Uq Q_R^p||_F^2 / ||Uq||_F^2 (reverse containment)
    s_out_contain = 0.0 # ||(Q_L^q)^T Up||_F^2 / ||Up||_F^2 (output-side energy of p captured by q's top-k)
    s_in_contain = 0.0  # ||Up Q_R^q||_F^2 / ||Up||_F^2     (input-side energy of p captured by q's top-k)
    log_norm_ratio = 0.0
    n_mod = len(dq)

    for m, (ql_q, qr_q, qlf_q, qrf_q, sq, n2_q) in dq.items():
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p = dp[m]
        # Top-k subspace overlaps (symmetric)
        ov_l = float((ql_q.T @ ql_p).square().sum().item()) / k_sub
        ov_r = float((qr_q.T @ qr_p).square().sum().item()) / k_sub
        s_out += ov_l
        s_in += ov_r
        s_dual += 0.5 * (ov_l + ov_r)

        # Exact Frobenius inner product <Uq, Up> via full SVD bases:
        # Uq = qlf_q @ diag(sq) @ qrf_q.T, Up = qlf_p @ diag(sp) @ qrf_p.T
        # <Uq, Up> = sum_{i,j} sq_i sp_j (qlf_q[:,i]^T qlf_p[:,j]) (qrf_q[:,i]^T qrf_p[:,j])
        cl = qlf_q.T @ qlf_p  # (r, r)
        cr = qrf_q.T @ qrf_p  # (r, r)
        ip = float(((sq[:, None] * sp[None, :]) * cl * cr).sum().item())
        denom_cos = math.sqrt(max(n2_q * n2_p, 1e-30))
        s_cos += ip / denom_cos
        s_ret_ip += ip / max(n2_p, 1e-30)
        s_ret_ip_rev += ip / max(n2_q, 1e-30)

        # Asymmetric top-k containment of Up inside q's top-k subspaces:
        # ||(ql_q)^T Up||_F^2 = || (ql_q^T qlf_p) diag(sp) ||_F^2
        proj_l = (ql_q.T @ qlf_p) * sp[None, :]  # (k, r)
        proj_r = (qr_q.T @ qrf_p) * sp[None, :]  # (k, r)
        s_out_contain += float(proj_l.square().sum().item()) / max(n2_p, 1e-30)
        s_in_contain += float(proj_r.square().sum().item()) / max(n2_p, 1e-30)

        # Bilateral containment of Up in q's top-k (ql_q, qr_q):
        # (ql_q^T Up qr_q) = (ql_q^T qlf_p) diag(sp) (qrf_p^T qr_q)
        bi_pq = ((ql_q.T @ qlf_p) * sp[None, :]) @ (qrf_p.T @ qr_q)
        s_proj_p_in_q += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)

        # Reverse bilateral containment of Uq in p's top-k (ql_p, qr_p):
        bi_qp = ((ql_p.T @ qlf_q) * sq[None, :]) @ (qrf_q.T @ qr_p)
        s_proj_q_in_p += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)

        log_norm_ratio += 0.5 * math.log(max(n2_q, 1e-30) / max(n2_p, 1e-30))

    return {
        "layer_cosine": s_cos / n_mod,
        "output_subspace": s_out / n_mod,
        "input_subspace": s_in / n_mod,
        "bilateral_subspace": s_dual / n_mod,
        "ancestor_retention_ip": s_ret_ip / n_mod,
        "reverse_retention_ip": s_ret_ip_rev / n_mod,
        "out_contain_p_in_q": s_out_contain / n_mod,
        "in_contain_p_in_q": s_in_contain / n_mod,
        "dual_contain_p_in_q": 0.5 * (s_out_contain + s_in_contain) / n_mod,
        "bilateral_energy_p_in_q": s_proj_p_in_q / n_mod,
        "bilateral_energy_q_in_p": s_proj_q_in_p / n_mod,
        "log_norm_ratio_q_over_p": log_norm_ratio / n_mod,
        # Directionality score: > 0 means p is likely ancestor of q
        "dir_energy_asym": (s_proj_p_in_q - s_proj_q_in_p) / n_mod,
        "dir_ip_asym": (s_ret_ip - s_ret_ip_rev) / n_mod,
    }


def main():
    print("=== Evaluating rich geometric & asymmetric scores on R47 (15 families x 6 steps) ===")
    # Inspect R47 training folder structure
    train_dir = R47 / "training"
    fams = sorted({p.name.rsplit("_", 1)[0] for p in train_dir.iterdir() if p.is_dir() and p.name.endswith("_D")})
    print(f"Found {len(fams)} families in R47: {fams[:5]} ...")
    steps = [60, 120, 240, 360, 480, 600]

    # Collect scores across steps for P, C, I3_120, I3_600, I3_ind_120, I3_ind_600, J3_120, J3_600
    rows = []
    for idx, fam in enumerate(fams, 1):
        cand_paths = {
            "P": train_dir / f"{fam}_P" / "checkpoint-120" / "adapter_model.safetensors",
            "C": train_dir / f"{fam}_C" / "checkpoint-120" / "adapter_model.safetensors",
            "I3_120": train_dir / f"{fam}_I3" / "checkpoint-120" / "adapter_model.safetensors",
            "I3_600": train_dir / f"{fam}_I3" / "checkpoint-600" / "adapter_model.safetensors",
            "I3ind_120": train_dir / f"{fam}_I3_ind" / "checkpoint-120" / "adapter_model.safetensors",
            "I3ind_600": train_dir / f"{fam}_I3_ind" / "checkpoint-600" / "adapter_model.safetensors",
            "J3_120": train_dir / f"{fam}_J3" / "checkpoint-120" / "adapter_model.safetensors",
            "J3_600": train_dir / f"{fam}_J3" / "checkpoint-600" / "adapter_model.safetensors",
        }
        # Check exact folder names for I3_ind if needed
        if not cand_paths["I3ind_120"].exists():
            alt = [p.name for p in train_dir.iterdir() if p.name.startswith(fam)]
            raise FileNotFoundError(f"Missing I3_ind for {fam}; found dirs: {alt}")

        cand_decomps = {role: precompute_module_decomp(p) for role, p in cand_paths.items()}
        for st in steps:
            q_path = train_dir / f"{fam}_D" / f"checkpoint-{st}" / "adapter_model.safetensors"
            dq = precompute_module_decomp(q_path)
            for role, dp in cand_decomps.items():
                sc = score_pair_rich(dq, dp)
                rows.append({"family": fam, "step": st, "role": role, **sc})
        if idx % 5 == 0:
            print(f"Processed {idx}/{len(fams)} R47 families", flush=True)

    # Save raw table
    out_csv = OUT_DIR / "r47_rich_scores.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Summarize decay across steps and separability vs I3ind and J3 and I3
    metrics = [
        "layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace",
        "ancestor_retention_ip", "out_contain_p_in_q", "in_contain_p_in_q",
        "dual_contain_p_in_q", "bilateral_energy_p_in_q", "dir_energy_asym", "dir_ip_asym"
    ]
    print("\n--- Median score of Ancestor P across steps (60 -> 600) vs Max(I3ind_120, I3ind_600) ---")
    by_fam_step = defaultdict(dict)
    for r in rows:
        by_fam_step[(r["family"], r["step"])][r["role"]] = r

    summary = {}
    for m in metrics:
        print(f"\nMetric: {m}")
        summary[m] = {}
        for st in steps:
            p_vals = np.array([by_fam_step[(fam, st)]["P"][m] for fam in fams])
            c_vals = np.array([by_fam_step[(fam, st)]["C"][m] for fam in fams])
            ind_max = np.array([max(by_fam_step[(fam, st)]["I3ind_120"][m], by_fam_step[(fam, st)]["I3ind_600"][m]) for fam in fams])
            j_max = np.array([max(by_fam_step[(fam, st)]["J3_120"][m], by_fam_step[(fam, st)]["J3_600"][m]) for fam in fams])
            i_max = np.array([max(by_fam_step[(fam, st)]["I3_120"][m], by_fam_step[(fam, st)]["I3_600"][m]) for fam in fams])
            top1_ind = int(np.sum(p_vals > ind_max))
            top1_i = int(np.sum(p_vals > i_max))
            # Check cross-step separability: can a single threshold separate P across all 6 steps from ind_max across all 6 steps?
            print(f"  step={st:3d}: P={np.median(p_vals):.4f} (min={np.min(p_vals):.4f}) | "
                  f"C={np.median(c_vals):.4f} | I3ind_max={np.median(ind_max):.4f} (max={np.max(ind_max):.4f}) | "
                  f"J3_max={np.median(j_max):.4f} | Top1(I3ind)={top1_ind}/15 | Top1(I3)={top1_i}/15")
            summary[m][str(st)] = {
                "P_med": float(np.median(p_vals)), "P_min": float(np.min(p_vals)),
                "C_med": float(np.median(c_vals)),
                "I3ind_med": float(np.median(ind_max)), "I3ind_max": float(np.max(ind_max)),
                "J3_med": float(np.median(j_max)), "I3_med": float(np.median(i_max)),
                "top1_I3ind": top1_ind, "top1_I3": top1_i,
            }
        # Pooled across all 6 steps (90 queries): P vs I3ind_max and vs J3_max
        all_p = np.array([by_fam_step[(fam, st)]["P"][m] for fam in fams for st in steps])
        all_ind = np.array([max(by_fam_step[(fam, st)]["I3ind_120"][m], by_fam_step[(fam, st)]["I3ind_600"][m]) for fam in fams for st in steps])
        all_j = np.array([max(by_fam_step[(fam, st)]["J3_120"][m], by_fam_step[(fam, st)]["J3_600"][m]) for fam in fams for st in steps])
        res_ind = roc_auc_and_fnir(all_p, all_ind, (0.05,))
        res_j = roc_auc_and_fnir(all_p, all_j, (0.05,))
        # Directionality accuracy on (D_st, P) and (D_st, C)
        if m.startswith("dir_"):
            acc_p = float(np.mean(all_p > 0))
            all_c = np.array([by_fam_step[(fam, st)]["C"][m] for fam in fams for st in steps])
            acc_c = float(np.mean(all_c > 0))
            print(f"  >> DIRECTIONALITY (>0 means ancestor->descendant): P->D={acc_p*100:.1f}%, C->D={acc_c*100:.1f}%")
        else:
            print(f"  >> POOLED 6-STEP (90q) vs I3ind: AUC={res_ind['auc']:.4f}, FNIR@5%={res_ind['fnir@fpir5']:.3f} | "
                  f"vs J3: AUC={res_j['auc']:.4f}, FNIR@5%={res_j['fnir@fpir5']:.3f}")

    (OUT_DIR / "r47_rich_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results to", OUT_DIR)


if __name__ == "__main__":
    main()

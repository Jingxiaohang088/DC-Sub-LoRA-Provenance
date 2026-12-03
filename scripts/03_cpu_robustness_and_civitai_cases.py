"""CPU Robustness Suite (zero GPU training) + Real-World Civitai Case Study + Two-Stage Retrieval Latency.

Evaluates gauge invariance, alpha scaling, SVD rank reduction, magnitude pruning,
Gaussian noise perturbation, and multi-LoRA weighted merging on 20 R46 TEST families,
plus full subspace/directional scoring on the 3 downloaded real Civitai continuation pairs.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import torch
from safetensors import safe_open

OUT_DIR = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")
R25 = Path(r"G:\LoRA_相关实验\25_Civitai公开续训案例_20261116")
R41 = Path(r"G:\LoRA_相关实验\41_公开原版200与100续训")


def load_ab_128(path: Path):
    mods = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        names = [k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")]
        for m in names:
            a = f.get_tensor(f"{m}.lora_A.weight").float()
            b = f.get_tensor(f"{m}.lora_B.weight").float()
            mods[m] = (a, b)
    return mods


def decomp_from_ab(mods: dict, k_sub: int = 6):
    """Compute per-module SVD representations from (A, B) pairs, supporting variable rank."""
    out = {}
    for m, (a, b) in mods.items():
        qa, ra = torch.linalg.qr(a.T)
        qb, rb = torch.linalg.qr(b)
        u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        # Numerical rank
        tol = float(s[0].item()) * max(b.shape[0], a.shape[1]) * 1.1920929e-7 if len(s) > 0 and s[0] > 0 else 0.0
        nrank = int((s > tol).sum().item())
        k_eff = min(k_sub, nrank)
        ql = qb @ u[:, :k_eff]
        qr = qa @ vh[:k_eff, :].T
        qlf = qb @ u[:, :nrank]
        qrf = qa @ vh[:nrank, :].T
        sf = s[:nrank]
        n2 = float((sf.double() ** 2).sum().item())
        out[m] = (ql, qr, qlf, qrf, sf, n2, k_eff)
    return out


def score_from_decomps(dq, dp, raw_ab_q=None, raw_ab_p=None):
    s_cos = s_out = s_in = s_bi = s_pq = s_qp = s_raw_ab = 0.0
    n_mod = 0
    for m, (ql_q, qr_q, qlf_q, qrf_q, sq, n2_q, kq) in dq.items():
        if m not in dp:
            continue
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p, kp = dp[m]
        if n2_q <= 1e-30 and n2_p <= 1e-30:
            continue
        n_mod += 1
        if n2_q <= 1e-30 or n2_p <= 1e-30:
            continue
        denom_k = max(kq, kp)
        ov_l = float((ql_q.T @ ql_p).square().sum().item()) / denom_k
        ov_r = float((qr_q.T @ qr_p).square().sum().item()) / denom_k
        s_out += ov_l
        s_in += ov_r
        s_bi += 0.5 * (ov_l + ov_r)

        cl = qlf_q.T @ qlf_p
        cr = qrf_q.T @ qrf_p
        ip = float(((sq[:, None] * sp[None, :]) * cl * cr).sum().item())
        s_cos += ip / math.sqrt(max(n2_q * n2_p, 1e-30))

        bi_pq = ((ql_q.T @ qlf_p) * sp[None, :]) @ (qrf_p.T @ qr_q)
        bi_qp = ((ql_p.T @ qlf_q) * sq[None, :]) @ (qrf_q.T @ qr_p)
        s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)

        if raw_ab_q is not None and raw_ab_p is not None:
            aq, bq = raw_ab_q[m]
            ap, bp = raw_ab_p[m]
            if aq.shape == ap.shape and bq.shape == bp.shape:
                vq = torch.cat([aq.flatten(), bq.flatten()])
                vp = torch.cat([ap.flatten(), bp.flatten()])
                s_raw_ab += float(torch.dot(vq, vp).item() / (vq.norm().item() * vp.norm().item() + 1e-12))

    if n_mod == 0:
        return {}
    bi = s_bi / n_mod
    asym = (s_pq - s_qp) / n_mod
    return {
        "raw_factor_cosine": s_raw_ab / n_mod,
        "layer_cosine": s_cos / n_mod,
        "output_subspace": s_out / n_mod,
        "input_subspace": s_in / n_mod,
        "bilateral_subspace": bi,
        "bilateral_energy_p_in_q": s_pq / n_mod,
        "dir_energy_asym": asym,
        "dc_sub_1.0": bi + 1.0 * max(0.0, asym),
        "dc_sub_1.5": bi + 1.5 * max(0.0, asym),
    }


def apply_transform(mods: dict, kind: str, param, other_mods: dict | None = None, rng: np.random.Generator | None = None):
    """Apply post-processing / adversarial evasion transform to a LoRA adapter."""
    out = {}
    for m, (a, b) in mods.items():
        r = a.shape[0]
        if kind == "clean":
            out[m] = (a.clone(), b.clone())
        elif kind == "gauge_reparam":
            # Random well-conditioned invertible M (r x r): B' = B M, A' = M^-1 A
            mat = torch.from_numpy(rng.standard_normal((r, r)).astype(np.float32)) + 2.0 * torch.eye(r)
            mat_inv = torch.linalg.inv(mat)
            out[m] = (mat_inv @ a, b @ mat)
        elif kind == "alpha_scale":
            # Equivalent to scaling B by param (changes effective update scale by param)
            out[m] = (a.clone(), b * float(param))
        elif kind == "svd_rank_reduce":
            r_new = int(param)
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b)
            u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            sqrt_s = torch.sqrt(s[:r_new].clamp_min(0.0))
            b_new = (qb @ u[:, :r_new]) * sqrt_s[None, :]
            a_new = sqrt_s[:, None] * (vh[:r_new, :] @ qa.T)
            out[m] = (a_new, b_new)
        elif kind == "magnitude_prune":
            frac = float(param)
            a_new = a.clone()
            b_new = b.clone()
            for t in (a_new, b_new):
                thresh = torch.quantile(t.abs().flatten(), frac)
                t[t.abs() < thresh] = 0.0
            out[m] = (a_new, b_new)
        elif kind == "gaussian_noise":
            rel_sigma = float(param)
            na = torch.from_numpy(rng.standard_normal(a.shape).astype(np.float32)) * (rel_sigma * a.std().item())
            nb = torch.from_numpy(rng.standard_normal(b.shape).astype(np.float32)) * (rel_sigma * b.std().item())
            out[m] = (a + na, b + nb)
        elif kind == "lora_merge":
            w = float(param)  # (1-w)*U_q + w*U_other represented as exact rank-(r1+r2) concatenation
            ao, bo = other_mods[m]
            a_cat = torch.cat([a, ao], dim=0)
            b_cat = torch.cat([(1.0 - w) * b, w * bo], dim=1)
            out[m] = (a_cat, b_cat)
        else:
            raise ValueError(kind)
    return out


def run_robustness_suite():
    print("=== 1. Running Post-Processing & Evasion Robustness Suite (24 R46 TEST families) ===")
    # Select 24 balanced TEST families (8 per domain) from R46
    cal_test = json.loads((R46 / "数据冻结.json").read_text(encoding="utf-8-sig"))
    fams_all = cal_test["families"] if isinstance(cal_test, dict) else cal_test
    test_by_dom = {"flowers": [], "pets": [], "vehicles": []}
    for f in fams_all:
        if f.get("split") == "TEST" and f["domain"] in test_by_dom:
            test_by_dom[f["domain"]].append(f["family_id"])
    fams = [fid for dom in ("flowers", "pets", "vehicles") for fid in test_by_dom[dom][:8]]
    print(f"  Selected {len(fams)} balanced TEST families (8/domain).")

    # Load 24 unrelated donor adapters (from different families' P) for multi-LoRA merge test
    train_dir = R46 / "training"
    transforms = [
        ("clean", None, "Clean (no attack)"),
        ("gauge_reparam", None, "Gauge reparam (BM, M^-1A)"),
        ("alpha_scale", 0.25, "Alpha scale (0.25x)"),
        ("alpha_scale", 4.0, "Alpha scale (4.0x)"),
        ("svd_rank_reduce", 6, "SVD rank reduction (8->6)"),
        ("svd_rank_reduce", 4, "SVD rank reduction (8->4)"),
        ("magnitude_prune", 0.30, "Magnitude pruning (30%)"),
        ("magnitude_prune", 0.50, "Magnitude pruning (50%)"),
        ("gaussian_noise", 0.10, "Gaussian noise (10% std)"),
        ("gaussian_noise", 0.30, "Gaussian noise (30% std)"),
        ("lora_merge", 0.20, "Multi-LoRA merge (80/20)"),
        ("lora_merge", 0.35, "Multi-LoRA merge (65/35)"),
        ("lora_merge", 0.50, "Multi-LoRA merge (50/50)"),
    ]

    rng = np.random.default_rng(20261126)
    # Preload P, C, I3_120, J3_120, D120 for the 24 families
    cache_ab = {}
    cache_dp = {}
    for fam in fams:
        for role, step in (("P", 120), ("C", 120), ("I3", 120), ("J3", 120), ("D", 120)):
            p = train_dir / f"{fam}_{role}/checkpoint-{step}/adapter_model.safetensors"
            ab = load_ab_128(p)
            cache_ab[(fam, role)] = ab
            if role != "D":
                cache_dp[(fam, role)] = decomp_from_ab(ab, k_sub=6)

    records = []
    for t_kind, t_param, t_label in transforms:
        stats = {m: {"top1_J": 0, "top1_I": 0, "p_scores": [], "j_scores": [], "i_scores": [], "c_scores": []}
                 for m in ("raw_factor_cosine", "layer_cosine", "output_subspace", "input_subspace",
                           "bilateral_subspace", "bilateral_energy_p_in_q", "dir_energy_asym",
                           "dc_sub_1.0", "dc_sub_1.5")}
        dir_correct = 0
        for idx, fam in enumerate(fams):
            donor_fam = fams[(idx + 12) % len(fams)]  # different domain donor
            q_ab = apply_transform(cache_ab[(fam, "D")], t_kind, t_param, other_mods=cache_ab[(donor_fam, "P")], rng=rng)
            dq = decomp_from_ab(q_ab, k_sub=6)
            sc_p = score_from_decomps(dq, cache_dp[(fam, "P")], q_ab, cache_ab[(fam, "P")])
            sc_c = score_from_decomps(dq, cache_dp[(fam, "C")], q_ab, cache_ab[(fam, "C")])
            sc_i = score_from_decomps(dq, cache_dp[(fam, "I3")], q_ab, cache_ab[(fam, "I3")])
            sc_j = score_from_decomps(dq, cache_dp[(fam, "J3")], q_ab, cache_ab[(fam, "J3")])
            if sc_p["dir_energy_asym"] > 0:
                dir_correct += 1
            for m in stats:
                stats[m]["p_scores"].append(sc_p[m])
                stats[m]["c_scores"].append(sc_c[m])
                stats[m]["i_scores"].append(sc_i[m])
                stats[m]["j_scores"].append(sc_j[m])
                if sc_p[m] > sc_j[m]:
                    stats[m]["top1_J"] += 1
                if sc_p[m] > sc_i[m]:
                    stats[m]["top1_I"] += 1

        row = {"transform": t_label, "kind": t_kind, "param": t_param, "n": len(fams),
               "dir_acc_P_to_D": dir_correct / len(fams)}
        for m, st in stats.items():
            # Compute AUC vs J3 and vs I3
            p_arr = np.array(st["p_scores"])
            i_arr = np.array(st["i_scores"])
            j_arr = np.array(st["j_scores"])
            auc_i = float((np.sum(p_arr[:, None] > i_arr[None, :]) + 0.5 * np.sum(p_arr[:, None] == i_arr[None, :])) / (len(p_arr) ** 2))
            auc_j = float((np.sum(p_arr[:, None] > j_arr[None, :]) + 0.5 * np.sum(p_arr[:, None] == j_arr[None, :])) / (len(p_arr) ** 2))
            row[m] = {
                "P_med": float(np.median(p_arr)),
                "I_med": float(np.median(i_arr)),
                "J_med": float(np.median(j_arr)),
                "top1_vs_I": st["top1_I"],
                "top1_vs_J": st["top1_J"],
                "auc_vs_I": auc_i,
                "auc_vs_J": auc_j,
            }
        records.append(row)
        print(f"  {t_label:28s} | RawAB(P={row['raw_factor_cosine']['P_med']:.3f}, Top1_I={row['raw_factor_cosine']['top1_vs_I']:2d}/24) | "
              f"Cos(P={row['layer_cosine']['P_med']:.3f}, Top1_I={row['layer_cosine']['top1_vs_I']:2d}/24) | "
              f"BiSub(P={row['bilateral_subspace']['P_med']:.3f}, Top1_I={row['bilateral_subspace']['top1_vs_I']:2d}/24) | "
              f"DC1.0(P={row['dc_sub_1.0']['P_med']:.3f}, Top1_I={row['dc_sub_1.0']['top1_vs_I']:2d}/24, Top1_J={row['dc_sub_1.0']['top1_vs_J']:2d}/24) | "
              f"DirAcc={row['dir_acc_P_to_D']*100:5.1f}%")

    (OUT_DIR / "robustness_suite.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def load_generic_lora_ab(path: Path):
    """Load standard LoRA (A/down, B/up) modules for arbitrary architectures (Z-Image, Krea2, NoobAI)."""
    mods = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        # Support both lora_A/lora_B and lora_down/lora_up
        for k in sorted(keys):
            if k.endswith(".lora_down.weight"):
                stem = k[:-len(".lora_down.weight")]
                b_key = stem + ".lora_up.weight"
                if b_key not in keys:
                    continue
                a = f.get_tensor(k).float()
                b = f.get_tensor(b_key).float()
            elif k.endswith(".lora_A.weight"):
                stem = k[:-len(".lora_A.weight")]
                b_key = stem + ".lora_B.weight"
                if b_key not in keys:
                    continue
                a = f.get_tensor(k).float()
                b = f.get_tensor(b_key).float()
            else:
                continue
            # Handle 1x1 conv (d_out, r, 1, 1) -> (d_out, r)
            if a.ndim == 4 and a.shape[2] == 1 and a.shape[3] == 1:
                a = a.squeeze(-1).squeeze(-1)
                b = b.squeeze(-1).squeeze(-1)
            if a.ndim != 2 or b.ndim != 2:
                continue
            # Scale alpha if present
            ak = stem + ".alpha"
            scale = 1.0
            if ak in keys:
                scale = float(f.get_tensor(ak).float().item()) / float(a.shape[0])
            mods[stem] = (a, b * scale)
    return mods


def run_civitai_real_cases():
    print("\n=== 2. Running Full Subspace & Directionality Analysis on Real Civitai Continuation Pairs ===")
    manifest = json.loads((R25 / "scoring_manifest.json").read_text(encoding="utf-8-sig"))
    wdir = R25 / "weights"
    case_results = []
    # Also evaluate cross-case / background negative scores where modules overlap
    for pair in manifest["pairs"]:
        q_path = wdir / f"{pair['query']}.safetensors"
        p_path = wdir / f"{pair['candidate']}.safetensors"
        t0 = time.perf_counter()
        q_ab = load_generic_lora_ab(q_path)
        p_ab = load_generic_lora_ab(p_path)
        common = sorted(set(q_ab.keys()) & set(p_ab.keys()))
        # Use k_sub = min(6, rank) per module via decomp_from_ab
        q_sub = {m: q_ab[m] for m in common}
        p_sub = {m: p_ab[m] for m in common}
        ranks_q = sorted({v[0].shape[0] for v in q_sub.values()})
        ranks_p = sorted({v[0].shape[0] for v in p_sub.values()})
        dq = decomp_from_ab(q_sub, k_sub=6)
        dp = decomp_from_ab(p_sub, k_sub=6)
        sc = score_from_decomps(dq, dp, q_sub, p_sub)
        elapsed = time.perf_counter() - t0
        entry = {
            "case": pair["case"],
            "query": pair["query"],
            "candidate": pair["candidate"],
            "label": pair["label"],
            "common_modules": len(common),
            "ranks_q": ranks_q,
            "ranks_p": ranks_p,
            "elapsed_sec": round(elapsed, 3),
            "scores": sc,
        }
        case_results.append(entry)
        print(f"  [{pair['case']}] mods={len(common)} ranks={ranks_p}->{ranks_q} ({elapsed:.2f}s) | "
              f"Cos={sc['layer_cosine']:.4f} OutSub={sc['output_subspace']:.4f} InSub={sc['input_subspace']:.4f} "
              f"BiSub={sc['bilateral_subspace']:.4f} BiEnergy={sc['bilateral_energy_p_in_q']:.4f} DirAsym={sc['dir_energy_asym']:+.4f}")

    # Also score the available background files on overlapping modules (descriptive unrelated controls!)
    bg_pairs = [
        ("Pokemon_P2 vs Noob_detail_background (unrelated, UNet overlap)", "Pokemon_P2", "Noob_detail_background"),
        ("Pokemon_P2 vs Noob_quality_background (unrelated, different base)", "Pokemon_P2", "Noob_quality_background"),
    ]
    bg_results = []
    for desc, qn, pn in bg_pairs:
        q_ab = load_generic_lora_ab(wdir / f"{qn}.safetensors")
        p_ab = load_generic_lora_ab(wdir / f"{pn}.safetensors")
        common = sorted(m for m in (set(q_ab.keys()) & set(p_ab.keys()))
                        if q_ab[m][0].shape[1] == p_ab[m][0].shape[1] and q_ab[m][1].shape[0] == p_ab[m][1].shape[0])
        if not common:
            continue
        dq = decomp_from_ab({m: q_ab[m] for m in common}, k_sub=6)
        dp = decomp_from_ab({m: p_ab[m] for m in common}, k_sub=6)
        sc = score_from_decomps(dq, dp)
        bg_results.append({"case": desc, "common_modules": len(common), "scores": sc})
        print(f"  [BG: {desc}] mods={len(common)} | Cos={sc['layer_cosine']:.4f} OutSub={sc['output_subspace']:.4f} "
              f"InSub={sc['input_subspace']:.4f} BiSub={sc['bilateral_subspace']:.4f} DirAsym={sc['dir_energy_asym']:+.4f}")

    (OUT_DIR / "civitai_real_cases.json").write_text(
        json.dumps({"continuation_pairs": case_results, "unrelated_controls": bg_results}, indent=2),
        encoding="utf-8",
    )


def main():
    run_robustness_suite()
    run_civitai_real_cases()
    print("\nDONE! Saved robustness_suite.json and civitai_real_cases.json")


if __name__ == "__main__":
    main()

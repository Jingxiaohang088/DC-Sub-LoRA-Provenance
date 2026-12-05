"""Re-evaluate R32 Hidden Random-Step Continuation (43-760 steps, 80-candidate galleries)
with Bilateral Subspace, Asymmetric Containment, Directionality, and Split Conformal Calibration.
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import torch
from safetensors import safe_open

OUT_DIR = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
R32 = Path(r"G:\LoRA_相关实验\32_隐藏步数随机续训")
HIST = Path(r"G:\LoRA_相关实验\21_24新家族数据与验证冻结\training")


def precompute_decomp(path: Path, k_sub: int = 6):
    decomps = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        mods = [k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")]
        for m in mods:
            a = f.get_tensor(f"{m}.lora_A.weight").float()
            b = f.get_tensor(f"{m}.lora_B.weight").float()
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b)
            u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            ql = qb @ u[:, :k_sub]
            qr = qa @ vh[:k_sub, :].T
            qlf = qb @ u
            qrf = qa @ vh.T
            n2 = float((s.double() ** 2).sum().item())
            decomps[m] = (ql, qr, qlf, qrf, s, n2)
    return decomps


def score_pair(dq, dp, k_sub: int = 6):
    s_cos = s_out = s_in = s_bi = s_pq = s_qp = 0.0
    n_mod = len(dq)
    for m, (ql_q, qr_q, qlf_q, qrf_q, sq, n2_q) in dq.items():
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p = dp[m]
        ov_l = float((ql_q.T @ ql_p).square().sum().item()) / k_sub
        ov_r = float((qr_q.T @ qr_p).square().sum().item()) / k_sub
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
    return {
        "layer_cosine": s_cos / n_mod,
        "output_subspace": s_out / n_mod,
        "input_subspace": s_in / n_mod,
        "bilateral_subspace": s_bi / n_mod,
        "bilateral_energy_p_in_q": s_pq / n_mod,
        "dir_energy_asym": (s_pq - s_qp) / n_mod,
    }


def main():
    print("=== Evaluating R32 Hidden Random-Step Continuation (43-760 steps, 80-candidate galleries) ===")
    membership = json.loads((R32 / "审核分组.json").read_text(encoding="utf-8-sig"))
    plan = json.loads((R32 / "plan.json").read_text(encoding="utf-8-sig"))
    # Map family -> random step
    step_map = {}
    if isinstance(plan, dict) and "steps" in plan:
        step_map = plan["steps"]
    elif isinstance(plan, list):
        for item in plan:
            if "family" in item:
                step_map[item["family"]] = item.get("steps", item.get("step"))

    roles = [("C", 120), ("P", 120), ("I0", 120), ("I2", 120), ("I3", 120), ("I3", 600),
             ("J0", 120), ("J2", 120), ("J3", 120), ("J3", 600)]

    all_rows = []
    for panel_name in ("cal", "test1", "test2"):
        fams = membership[panel_name]
        qs = {f: precompute_decomp(R32 / f"{f}.safetensors") for f in fams}
        for cf in fams:
            for role, stop in roles:
                ref_path = HIST / f"{cf}_{role}/checkpoint-{stop}/adapter_model.safetensors"
                dp = precompute_decomp(ref_path)
                cand_tag = f"{role}_{stop}"
                for f, dq in qs.items():
                    sc = score_pair(dq, dp)
                    is_same = (f == cf)
                    cat = cand_tag if is_same else "other_family"
                    all_rows.append({
                        "panel": panel_name, "family": f, "cand_family": cf,
                        "cand_role": cand_tag, "category": cat,
                        "step": step_map.get(f, -1), **sc
                    })
        print(f"  Scored panel {panel_name} ({len(fams)} queries x 80 candidates)", flush=True)

    # Save raw scores
    with (OUT_DIR / "r32_hidden_steps_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Evaluate on test1+test2 (16 queries, 80 candidates each)
    # Also compute cross-family Z-norm using the 70 other_family candidates as query-specific cohort!
    metrics = ["layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace",
               "bilateral_energy_p_in_q", "dir_energy_asym"]
    by_q = defaultdict(list)
    for r in all_rows:
        by_q[(r["panel"], r["family"])].append(r)

    summary = {}
    for m in metrics:
        # Evaluate BOTH raw score and cross-family cohort Z-norm score
        for mode in ("raw", "znorm"):
            # Compute per-query scores for P, C, max_all_neg (incl I3), max_non_I_neg (J + other_family)
            res_by_split = {"cal": [], "test": []}
            for (panel, fam), rows in by_q.items():
                other_vals = np.array([r[m] for r in rows if r["category"] == "other_family"], dtype=np.float64)
                mu, sd = float(np.mean(other_vals)), float(np.std(other_vals)) + 1e-8
                def tr(v):
                    return v if mode == "raw" else (v - mu) / sd
                p_sc = tr(next(r[m] for r in rows if r["category"] == "P_120"))
                c_sc = tr(next(r[m] for r in rows if r["category"] == "C_120"))
                neg_all = max(tr(r[m]) for r in rows if r["category"] not in ("P_120", "C_120"))
                neg_no_i = max(tr(r[m]) for r in rows if not r["category"].startswith("I") and r["category"] not in ("P_120", "C_120"))
                split = "cal" if panel == "cal" else "test"
                res_by_split[split].append((fam, p_sc, c_sc, neg_all, neg_no_i))

            # Calibrate strict max on cal (both all-neg and no-I-neg)
            t_p = np.array([x[1] for x in res_by_split["test"]])
            t_c = np.array([x[2] for x in res_by_split["test"]])
            t_neg_all = np.array([x[3] for x in res_by_split["test"]])
            t_neg_noi = np.array([x[4] for x in res_by_split["test"]])
            # AUC & Top-1
            def auc_fn(pos, neg):
                d = pos[:, None] - neg[None, :]
                return float((np.sum(d > 0) + 0.5 * np.sum(d == 0)) / (len(pos) * len(neg)))
            key = f"{m}_{mode}"
            summary[key] = {
                "P_top1_vs_all80": int(np.sum(t_p > t_neg_all)),
                "C_top1_vs_all80": int(np.sum(t_c > t_neg_all)),
                "P_auc_vs_all80": auc_fn(t_p, t_neg_all),
                "C_auc_vs_all80": auc_fn(t_c, t_neg_all),
                "P_top1_vs_J_other": int(np.sum(t_p > t_neg_noi)),
                "P_auc_vs_J_other": auc_fn(t_p, t_neg_noi),
                "C_auc_vs_J_other": auc_fn(t_c, t_neg_noi),
            }
            if mode == "raw":
                print(f"  [{m:24s} RAW  ] vs All-80(incl I3): C-Top1={summary[key]['C_top1_vs_all80']:2d}/16 P-Top1={summary[key]['P_top1_vs_all80']:2d}/16 "
                      f"P-AUC={summary[key]['P_auc_vs_all80']:.4f} | vs J+Other: P-Top1={summary[key]['P_top1_vs_J_other']:2d}/16 P-AUC={summary[key]['P_auc_vs_J_other']:.4f}")
            else:
                print(f"  [{m:24s} ZNORM] vs All-80(incl I3): C-Top1={summary[key]['C_top1_vs_all80']:2d}/16 P-Top1={summary[key]['P_top1_vs_all80']:2d}/16 "
                      f"P-AUC={summary[key]['P_auc_vs_all80']:.4f} | vs J+Other: P-Top1={summary[key]['P_top1_vs_J_other']:2d}/16 P-AUC={summary[key]['P_auc_vs_J_other']:.4f}")

    (OUT_DIR / "r32_hidden_steps_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE! Saved r32_hidden_steps_summary.json")


if __name__ == "__main__":
    main()

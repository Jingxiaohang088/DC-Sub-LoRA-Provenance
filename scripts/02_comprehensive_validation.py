"""Comprehensive open-set curve analysis, cluster bootstrap CIs, directionality,
and Cohort/Conformal calibration evaluation across R44, R46, and R47.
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

R44 = Path(r"G:\LoRA_相关实验\44_输出主方向与指纹范围复验_20261123")
R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")
R47 = Path(r"G:\LoRA_相关实验\47_独立随机流与多步复验_20261125")


def compute_open_set_metrics(pos: np.ndarray, neg_max: np.ndarray, fpir_levels=(0.01, 0.05)):
    """Compute AUC, Top-1 (paired), FNIR@FPIR, and DET curve points."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg_max, dtype=np.float64)
    n = len(pos)
    diff = pos[:, None] - neg[None, :]
    auc = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (n * len(neg)))
    top1 = float(np.mean(pos > neg)) if len(pos) == len(neg) else float("nan")

    # Compute exact DET curve over all unique thresholds
    all_vals = np.unique(np.concatenate([pos, neg]))
    # Sort descending
    thresholds = np.concatenate([[all_vals.max() + 1e-9], all_vals[::-1], [all_vals.min() - 1e-9]])
    fpir_curve = np.array([np.mean(neg > t) for t in thresholds])
    fnir_curve = np.array([np.mean(pos <= t) for t in thresholds])

    # EER (minimum |FPIR - FNIR|)
    idx_eer = int(np.argmin(np.abs(fpir_curve - fnir_curve)))
    eer = float(0.5 * (fpir_curve[idx_eer] + fnir_curve[idx_eer]))

    out = {
        "n": int(n),
        "auc": auc,
        "eer": eer,
        "top1": top1,
    }
    for alpha in fpir_levels:
        # Strictest threshold with FPIR <= alpha
        valid = np.where(fpir_curve <= alpha + 1e-12)[0]
        if len(valid) > 0:
            best_idx = valid[np.argmin(fnir_curve[valid])]
            out[f"fnir@fpir{int(alpha*100)}"] = float(fnir_curve[best_idx])
            out[f"emp_fpir@{int(alpha*100)}"] = float(fpir_curve[best_idx])
        else:
            out[f"fnir@fpir{int(alpha*100)}"] = 1.0
            out[f"emp_fpir@{int(alpha*100)}"] = 1.0
    return out, (fpir_curve.tolist(), fnir_curve.tolist())


def cluster_bootstrap_ci(pos: np.ndarray, neg_max: np.ndarray, clusters: list[str],
                         n_boot: int = 5000, seed: int = 20261126):
    """Family-level cluster bootstrap 95% CI for AUC, Top-1, and FNIR@FPIR=5%."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(clusters))
    c_to_idx = defaultdict(list)
    for i, c in enumerate(clusters):
        c_to_idx[c].append(i)
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg_max, dtype=np.float64)
    n_c = len(uniq)
    aucs, top1s, fnirs5 = [], [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_c, size=n_c)
        idx = [i for k in sampled for i in c_to_idx[uniq[k]]]
        p_b = pos[idx]
        n_b = neg[idx]
        m, _ = compute_open_set_metrics(p_b, n_b, (0.05,))
        aucs.append(m["auc"])
        top1s.append(m["top1"])
        fnirs5.append(m["fnir@fpir5"])
    return {
        "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "top1_ci95": [float(np.percentile(top1s, 2.5)), float(np.percentile(top1s, 97.5))],
        "fnir5_ci95": [float(np.percentile(fnirs5, 2.5)), float(np.percentile(fnirs5, 97.5))],
    }


def analyze_r44_public():
    """Analyze SD 1.5 (200-cand, 150 chains) and SDXL (100-cand, 80 chains) public galleries."""
    print("=== 1. Analyzing R44 Public Galleries (SD 1.5 & SDXL) ===")
    path = R44 / "普通续训_逐题.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    results = {}
    det_curves = {}
    for arch in ("sd15", "sdxl"):
        results[arch] = {}
        det_curves[arch] = {}
        methods = sorted({r["method"] for r in rows if r["architecture"] == arch and r["panel"] == "TEST"})
        for m in methods:
            # Ancestor-only scene 'P' for positive scores; scene 'empty' (or 'none') for negative max
            sub = [r for r in rows if r["architecture"] == arch and r["panel"] == "TEST" and r["method"] == m]
            scenes = sorted({r["scene"] for r in sub})
            p_rows = [r for r in sub if r["scene"] == "P"]
            c_rows = [r for r in sub if r["scene"] == "C"]
            empty_scene = [s for s in scenes if s not in ("CP", "C", "P")][0]
            e_rows = [r for r in sub if r["scene"] == empty_scene]
            # Align by family
            e_map = {r["family"]: float(r["background_score"]) for r in e_rows}
            p_pos, p_neg, p_fams = [], [], []
            for r in p_rows:
                if r["true_score"] == "" or r["family"] not in e_map:
                    continue
                p_pos.append(float(r["true_score"]))
                p_neg.append(e_map[r["family"]])
                p_fams.append(r["family"])
            c_pos, c_neg = [], []
            for r in c_rows:
                if r["true_score"] == "" or r["family"] not in e_map:
                    continue
                c_pos.append(float(r["true_score"]))
                c_neg.append(e_map[r["family"]])
            met_p, det_p = compute_open_set_metrics(p_pos, p_neg, (0.01, 0.05))
            ci_p = cluster_bootstrap_ci(p_pos, p_neg, p_fams, n_boot=2000)
            met_c, _ = compute_open_set_metrics(c_pos, c_neg, (0.01, 0.05))
            # Also check CAL Split Conformal at alpha=0.05 on CAL empty_scene
            cal_e = [float(r["background_score"]) for r in rows
                     if r["architecture"] == arch and r["panel"] == "CAL" and r["method"] == m and r["scene"] == empty_scene]
            # Split conformal threshold: ceil((1-alpha)*(n+1))/n quantile of calibration negative max scores
            cal_arr = np.sort(np.asarray(cal_e, dtype=np.float64))
            n_cal = len(cal_arr)
            conf_eval = {}
            for alpha in (0.05, 0.10):
                q_idx = min(n_cal - 1, int(math.ceil((1.0 - alpha) * (n_cal + 1))) - 1)
                tau_c = float(cal_arr[q_idx])
                conf_eval[f"conformal_a{int(alpha*100)}"] = {
                    "tau": tau_c,
                    "P_recall": float(np.mean(np.array(p_pos) > tau_c)),
                    "C_recall": float(np.mean(np.array(c_pos) > tau_c)),
                    "FPIR": float(np.mean(np.array(p_neg) > tau_c)),
                }
            results[arch][m] = {
                "ancestor": {**met_p, **ci_p},
                "parent": met_c,
                "conformal": conf_eval,
                "n_cal": n_cal,
            }
            det_curves[arch][m] = {"fpir": det_p[0], "fnir": det_p[1]}
            print(f"  [{arch}] {m}: P-AUC={met_p['auc']:.4f} [{ci_p['auc_ci95'][0]:.4f},{ci_p['auc_ci95'][1]:.4f}], "
                  f"P-FNIR@1%={met_p['fnir@fpir1']:.4f}, P-FNIR@5%={met_p['fnir@fpir5']:.4f}, "
                  f"Conf(a=5%) P-Rec={conf_eval['conformal_a5']['P_recall']:.3f} FPIR={conf_eval['conformal_a5']['FPIR']:.3f}")
    return results, det_curves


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


def bilateral_energy_and_dir(dq, dp):
    s_pq, s_qp = 0.0, 0.0
    n_mod = len(dq)
    for m, (ql_q, qr_q, qlf_q, qrf_q, sq, n2_q) in dq.items():
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p = dp[m]
        bi_pq = ((ql_q.T @ qlf_p) * sp[None, :]) @ (qrf_p.T @ qr_q)
        bi_qp = ((ql_p.T @ qlf_q) * sq[None, :]) @ (qrf_q.T @ qr_p)
        s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)
    return s_pq / n_mod, s_qp / n_mod, (s_pq - s_qp) / n_mod


def analyze_r46_all_methods():
    """Aggregate all R46 methods (4 geometric + internal cosines + LoRA-Hash + probes + new asymmetric)
    with full ROC/DET, FNIR@FPIR, Cluster Bootstrap CIs, Directionality, and Cohort/Conformal calibration.
    """
    print("\n=== 2. Analyzing R46 Hard Negatives (12 CAL + 60 TEST) ===")
    score_files = [
        R46 / "evaluation/subspace_diagnostics",
        R46 / "evaluation/internal_cosines",
        R46 / "evaluation/external_lorahash",
        R46 / "evaluation/external_probes",
    ]
    # Load all scores: split -> (fam, step, method) -> {role: score}
    data = {"CAL": defaultdict(dict), "TEST": defaultdict(dict)}
    fam_domain = {}
    for base in score_files:
        for split in ("CAL", "TEST"):
            p = base / split / "scores.csv"
            if not p.exists():
                continue
            for r in csv.DictReader(p.open(encoding="utf-8-sig")):
                fam = r["family_id"]
                fam_domain[fam] = r["domain"]
                key = (fam, int(r["D_step"]), r["method"])
                data[split][key][r["candidate_role"]] = float(r["score"])

    # Also compute asymmetric bilateral energy & directionality on all 72 R46 families!
    print("  Computing gauge-invariant asymmetric bilateral containment & directionality on all 72 R46 families...")
    train_dir = R46 / "training"
    fams_by_split = {
        split: sorted({k[0] for k in data[split].keys()})
        for split in ("CAL", "TEST")
    }
    dir_stats = {"CAL": [], "TEST": []}
    for split in ("CAL", "TEST"):
        for idx, fam in enumerate(fams_by_split[split], 1):
            cands = {
                "P": precompute_decomp(train_dir / f"{fam}_P/checkpoint-120/adapter_model.safetensors"),
                "C": precompute_decomp(train_dir / f"{fam}_C/checkpoint-120/adapter_model.safetensors"),
                "I120": precompute_decomp(train_dir / f"{fam}_I3/checkpoint-120/adapter_model.safetensors"),
                "I600": precompute_decomp(train_dir / f"{fam}_I3/checkpoint-600/adapter_model.safetensors"),
                "J120": precompute_decomp(train_dir / f"{fam}_J3/checkpoint-120/adapter_model.safetensors"),
                "J600": precompute_decomp(train_dir / f"{fam}_J3/checkpoint-600/adapter_model.safetensors"),
            }
            # Also P -> C directionality
            _, _, dir_pc = bilateral_energy_and_dir(cands["C"], cands["P"])
            for st in (120, 600):
                dq = precompute_decomp(train_dir / f"{fam}_D/checkpoint-{st}/adapter_model.safetensors")
                for role, dp in cands.items():
                    pq, qp, dasym = bilateral_energy_and_dir(dq, dp)
                    data[split][(fam, st, "bilateral_energy_p_in_q")][role] = pq
                    data[split][(fam, st, "dir_energy_asym")][role] = dasym
                    if role in ("P", "C"):
                        dir_stats[split].append({
                            "family": fam, "step": st, "pair": f"{role}->D{st}",
                            "p_in_q": pq, "q_in_p": qp, "asym": dasym, "correct": int(dasym > 0)
                        })
            dir_stats[split].append({
                "family": fam, "step": 120, "pair": "P->C",
                "p_in_q": 0.0, "q_in_p": 0.0, "asym": dir_pc, "correct": int(dir_pc > 0)
            })
        print(f"    Finished {split} ({len(fams_by_split[split])} families)", flush=True)

    # Check directionality accuracy on R46 TEST
    for pair_label in ("P->C", "P->D120", "C->D120", "P->D600", "C->D600"):
        sub = [x for x in dir_stats["TEST"] if x["pair"] == pair_label]
        acc = np.mean([x["correct"] for x in sub])
        med = np.median([x["asym"] for x in sub])
        print(f"  [Directionality R46 TEST] {pair_label}: {sum(x['correct'] for x in sub)}/{len(sub)} ({acc*100:.1f}%), median asym={med:.4f}")

    # Load public_scores.npz for Cohort Z-norm check on layer_cosine & output_subspace
    pub_npz = np.load(R46 / "evaluation/mixed_gallery_v1/public_scores.npz", allow_pickle=True)
    pub_scores = pub_npz["scores"]  # (2, 144, 200)
    pub_methods = [str(x) for x in pub_npz["methods"]]
    pub_qids = [str(x) for x in pub_npz["query_ids"]]
    print("  public_scores.npz methods:", pub_methods, "sample qids:", pub_qids[:4])
    # Map (fam, step, method) -> (mean, std) across 200 public LoRAs
    cohort_stats = {}
    for mi, mname in enumerate(pub_methods):
        for qi, qid in enumerate(pub_qids):
            # qid format e.g. R46-F01@120 or similar
            if "@" in qid:
                fam, st_s = qid.split("@")
                st = int(st_s)
            elif "_D_" in qid:
                fam, st_s = qid.split("_D_")
                st = int(st_s)
            else:
                parts = qid.replace(":", "_").split("_")
                fam, st = parts[0], int(parts[-1])
            vals = pub_scores[mi, qi, :]
            cohort_stats[(fam, st, mname)] = (float(np.mean(vals)), float(np.std(vals)))

    # Evaluate all methods on R46 TEST across (step in 120, 600) x (branch in I3, J3)
    methods_all = sorted({k[2] for k in data["TEST"].keys()})
    summary_r46 = {}
    det_r46 = {}
    for m in methods_all:
        summary_r46[m] = {}
        det_r46[m] = {}
        for branch, roles in (("I3", ("I120", "I600")), ("J3", ("J120", "J600"))):
            for st in (120, 600):
                p_vals, c_vals, bg_vals, fams = [], [], [], []
                for fam in fams_by_split["TEST"]:
                    d = data["TEST"].get((fam, st, m))
                    if not d or "P" not in d:
                        continue
                    p_vals.append(d["P"])
                    c_vals.append(d["C"])
                    bg_vals.append(max(d[roles[0]], d[roles[1]]))
                    fams.append(fam)
                if not p_vals:
                    continue
                met_p, det_p = compute_open_set_metrics(p_vals, bg_vals, (0.01, 0.05))
                ci_p = cluster_bootstrap_ci(p_vals, bg_vals, fams, n_boot=2000)
                met_c, _ = compute_open_set_metrics(c_vals, bg_vals, (0.01, 0.05))
                key_str = f"{branch}_step{st}"
                summary_r46[m][key_str] = {"ancestor": {**met_p, **ci_p}, "parent": met_c}
                det_r46[m][key_str] = {"fpir": det_p[0], "fnir": det_p[1]}

        # Print concise headline for key methods
        if m in ("layer_cosine", "output_subspace_k6", "input_subspace_k6",
                 "mean_input_output_subspace_k6", "bilateral_energy_p_in_q",
                 "dir_energy_asym", "lorahash_256", "neural_lineage", "shang_standard_bn"):
            i120 = summary_r46[m].get("I3_step120", {}).get("ancestor", {})
            i600 = summary_r46[m].get("I3_step600", {}).get("ancestor", {})
            j600 = summary_r46[m].get("J3_step600", {}).get("ancestor", {})
            print(f"  [{m:30s}] I3@120: AUC={i120.get('auc',0):.4f} Top1={i120.get('top1',0):.3f} FNIR@5%={i120.get('fnir@fpir5',1):.3f} | "
                  f"I3@600: AUC={i600.get('auc',0):.4f} Top1={i600.get('top1',0):.3f} | "
                  f"J3@600: AUC={j600.get('auc',0):.4f} Top1={j600.get('top1',0):.3f}")

    # Test Cohort Z-norm effect on layer_cosine & output_subspace_k6!
    print("\n  --- Checking Public-Cohort Z-Norm on R46 (output_subspace_k6 & layer_cosine) ---")
    znorm_res = {}
    for mname in pub_methods:
        if (fams_by_split["TEST"][0], 120, mname) not in cohort_stats:
            continue
        for branch, roles in (("I3", ("I120", "I600")), ("J3", ("J120", "J600"))):
            # Pooled across step 120 & 600: compare Raw vs Z-norm!
            raw_p, raw_bg, z_p, z_bg = [], [], [], []
            for st in (120, 600):
                for fam in fams_by_split["TEST"]:
                    d = data["TEST"][(fam, st, mname)]
                    mu, sd = cohort_stats[(fam, st, mname)]
                    p_raw = d["P"]
                    b_raw = max(d[roles[0]], d[roles[1]])
                    raw_p.append(p_raw); raw_bg.append(b_raw)
                    z_p.append((p_raw - mu) / (sd + 1e-8))
                    z_bg.append((b_raw - mu) / (sd + 1e-8))
            m_raw, _ = compute_open_set_metrics(raw_p, raw_bg, (0.05,))
            m_z, _ = compute_open_set_metrics(z_p, z_bg, (0.05,))
            znorm_res[f"{mname}_{branch}_pooled"] = {"raw": m_raw, "znorm": m_z}
            print(f"    {mname} ({branch}, pooled 120+600): Raw AUC={m_raw['auc']:.4f} FNIR@5%={m_raw['fnir@fpir5']:.3f} -> "
                  f"Z-Norm AUC={m_z['auc']:.4f} FNIR@5%={m_z['fnir@fpir5']:.3f}")

    # Save R46 & R44 outputs
    (OUT_DIR / "r46_comprehensive_summary.json").write_text(
        json.dumps({"summary": summary_r46, "znorm": znorm_res, "directionality_test": dir_stats["TEST"]}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "r46_det_curves.json").write_text(json.dumps(det_r46), encoding="utf-8")
    return summary_r46, dir_stats


def main():
    r44_res, r44_det = analyze_r44_public()
    (OUT_DIR / "r44_comprehensive_summary.json").write_text(json.dumps(r44_res, indent=2), encoding="utf-8")
    (OUT_DIR / "r44_det_curves.json").write_text(json.dumps(r44_det), encoding="utf-8")
    analyze_r46_all_methods()
    print("\nDONE! All comprehensive curve & directionality results saved to", OUT_DIR)


if __name__ == "__main__":
    main()

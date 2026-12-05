"""Statistical Rigor & Family-Level Split Conformal Audit across R46, R47, R32, and Public Galleries."""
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

RES = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")


def open_set_with_cluster_ci(pos: np.ndarray, neg: np.ndarray, clusters: list[str], n_boot: int = 2000):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    auc = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))
    top1 = float(np.mean(pos > neg))
    all_v = np.unique(np.concatenate([pos, neg]))
    th = np.concatenate([[all_v.max() + 1e-9], all_v[::-1], [all_v.min() - 1e-9]])
    fpir = np.array([np.mean(neg > t) for t in th])
    fnir = np.array([np.mean(pos <= t) for t in th])
    out = {"n": len(pos), "auc": auc, "top1": top1}
    for a in (0.01, 0.05):
        v = np.where(fpir <= a + 1e-12)[0]
        idx = v[np.argmin(fnir[v])]
        out[f"fnir@fpir{int(a*100)}"] = float(fnir[idx])
        out[f"emp_fpir@{int(a*100)}"] = float(fpir[idx])

    uniq = sorted(set(clusters))
    c_to_idx = defaultdict(list)
    for i, c in enumerate(clusters):
        c_to_idx[c].append(i)
    rng = np.random.default_rng(20261126)
    aucs, top1s = [], []
    for _ in range(n_boot):
        samp = rng.integers(0, len(uniq), size=len(uniq))
        idx = [i for k in samp for i in c_to_idx[uniq[k]]]
        pb, nb = pos[idx], neg[idx]
        db = pb[:, None] - nb[None, :]
        aucs.append(float((np.sum(db > 0) + 0.5 * np.sum(db == 0)) / (len(pb) * len(nb))))
        top1s.append(float(np.mean(pb > nb)))
    out["auc_ci95"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    out["top1_ci95"] = [float(np.percentile(top1s, 2.5)), float(np.percentile(top1s, 97.5))]
    return out


def audit_r46():
    # Load R46 DC-Sub raw CSV (has both CAL and TEST)
    r46_rows = list(csv.DictReader((RES / "r46_dc_sub_raw.csv").open(encoding="utf-8")))
    idx46 = defaultdict(dict)
    for r in r46_rows:
        idx46[(r["split"], r["family_id"], int(r["D_step"]))][r["role"]] = {
            k: float(r[k]) for k in ("output_subspace", "input_subspace", "bilateral_subspace", "dir_energy_asym")
        }
    cal_fams = sorted({r["family_id"] for r in r46_rows if r["split"] == "CAL"})
    test_fams = sorted({r["family_id"] for r in r46_rows if r["split"] == "TEST"})

    # Also load archived R46 TEST methods for pooled-step comparison
    arch_scores = defaultdict(dict)
    for sub in ("subspace_diagnostics", "internal_cosines", "external_lorahash", "external_probes"):
        p = R46 / "evaluation" / sub / "TEST" / "scores.csv"
        if p.exists():
            for r in csv.DictReader(p.open(encoding="utf-8-sig")):
                arch_scores[(r["method"], r["family_id"], int(r["D_step"]))][r["candidate_role"]] = float(r["score"])

    # Family-level Split Conformal on n=12 CAL families
    conformal_audit = {}
    pooled_summary = {}
    for lam in (0.0, 1.0, 1.5):
        def sc(d):
            return d["bilateral_subspace"] + lam * max(0.0, d["dir_energy_asym"])

        # Family-level max across steps (120, 600) and branches (I3, J3)
        fam_maxima = []
        for f in cal_fams:
            m_f = max(
                sc(idx46[("CAL", f, st)][role])
                for st in (120, 600)
                for role in ("I120", "I600", "J120", "J600")
            )
            fam_maxima.append(m_f)
        fam_sorted = np.sort(np.array(fam_maxima))
        # Exact split conformal for n=12:
        # tau_max (order stat 12/12) guarantees E[FPIR] <= 1/(12+1) = 7.69%
        # order stat 11/12 guarantees E[FPIR] <= 2/13 = 15.38%
        tau_fam_max = float(fam_sorted[-1])
        tau_fam_2nd = float(fam_sorted[-2])

        # Pooled TEST (steps 120 + 600 -> 120 queries across 60 families) under I3 and J3
        res_lam = {"tau_family_max_alpha7_7": tau_fam_max, "tau_family_2nd_alpha15_4": tau_fam_2nd, "branches": {}}
        for br, roles in (("I3", ("I120", "I600")), ("J3", ("J120", "J600"))):
            p_all, c_all, bg_all, clus = [], [], [], []
            for st in (120, 600):
                for f in test_fams:
                    d = idx46[("TEST", f, st)]
                    p_all.append(sc(d["P"]))
                    c_all.append(sc(d["C"]))
                    bg_all.append(max(sc(d[roles[0]]), sc(d[roles[1]])))
                    clus.append(f)
            p_arr, c_arr, bg_arr = map(np.array, (p_all, c_all, bg_all))
            met_p = open_set_with_cluster_ci(p_arr, bg_arr, clus)
            met_c = open_set_with_cluster_ci(c_arr, bg_arr, clus)
            res_lam["branches"][br] = {
                "pooled_ancestor": met_p,
                "pooled_parent": met_c,
                "at_tau_family_max": {
                    "P_rec": int(np.sum(p_arr > tau_fam_max)),
                    "C_rec": int(np.sum(c_arr > tau_fam_max)),
                    "FPIR": int(np.sum(bg_arr > tau_fam_max)),
                    "family_max_FPIR": int(sum(
                        max(sc(idx46[("TEST", f, 120)][r]) for r in roles) > tau_fam_max or
                        max(sc(idx46[("TEST", f, 600)][r]) for r in roles) > tau_fam_max
                        for f in test_fams
                    )),
                },
                "at_tau_family_2nd": {
                    "P_rec": int(np.sum(p_arr > tau_fam_2nd)),
                    "C_rec": int(np.sum(c_arr > tau_fam_2nd)),
                    "FPIR": int(np.sum(bg_arr > tau_fam_2nd)),
                },
            }
        conformal_audit[f"dc_sub_{lam}"] = res_lam

    # Pooled 120-query stats for baseline R46 methods under I3
    for m_name in ("layer_cosine", "output_subspace_k6", "input_subspace_k6",
                   "mean_input_output_subspace_k6", "shang_standard_bn", "lorahash_256", "neural_lineage"):
        p_all, c_all, bg_all, clus = [], [], [], []
        for st in (120, 600):
            for f in test_fams:
                d = arch_scores[(m_name, f, st)]
                p_all.append(d["P"])
                c_all.append(d["C"])
                bg_all.append(max(d["I120"], d["I600"]))
                clus.append(f)
        pooled_summary[m_name] = {
            "I3_pooled_ancestor": open_set_with_cluster_ci(np.array(p_all), np.array(bg_all), clus),
            "I3_pooled_parent": open_set_with_cluster_ci(np.array(c_all), np.array(bg_all), clus),
        }

    return {"conformal_audit": conformal_audit, "baseline_I3_pooled": pooled_summary}


def audit_r47():
    r47_rows = list(csv.DictReader((RES / "r47_rich_scores.csv").open(encoding="utf-8")))
    by_fs = defaultdict(dict)
    for r in r47_rows:
        by_fs[(r["family"], int(r["step"]))][r["role"]] = {
            k: float(v) for k, v in r.items() if k not in ("family", "step", "role")
        }
    fams = sorted({r["family"] for r in r47_rows})
    steps = [60, 120, 240, 360, 480, 600]
    out = {}
    for lam in (0.0, 1.0, 1.5, 2.0):
        out[str(lam)] = {}
        for st in steps:
            def sc(f, role):
                d = by_fs[(f, st)][role]
                return d["bilateral_subspace"] + lam * max(0.0, d["dir_energy_asym"])
            pv = np.array([sc(f, "P") for f in fams])
            cv = np.array([sc(f, "C") for f in fams])
            i3 = np.array([max(sc(f, "I3_120"), sc(f, "I3_600")) for f in fams])
            ind = np.array([max(sc(f, "I3ind_120"), sc(f, "I3ind_600")) for f in fams])
            j3 = np.array([max(sc(f, "J3_120"), sc(f, "J3_600")) for f in fams])
            out[str(lam)][str(st)] = {
                "P_med": float(np.median(pv)), "P_q25": float(np.percentile(pv, 25)), "P_q75": float(np.percentile(pv, 75)),
                "C_med": float(np.median(cv)), "C_q25": float(np.percentile(cv, 25)), "C_q75": float(np.percentile(cv, 75)),
                "I3_med": float(np.median(i3)), "I3ind_med": float(np.median(ind)), "J3_med": float(np.median(j3)),
                "Top1_I3": int(np.sum(pv > i3)), "Top1_I3ind": int(np.sum(pv > ind)), "Top1_J3": int(np.sum(pv > j3)),
            }
    return out


def audit_r32():
    r32_rows = list(csv.DictReader((RES / "r32_hidden_steps_scores.csv").open(encoding="utf-8")))
    by_q = defaultdict(list)
    for r in r32_rows:
        by_q[(r["panel"], r["family"])].append(r)

    out = {}
    for m_name in ("layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dc_sub_1.0", "dc_sub_1.5"):
        cal_all, cal_noi = [], []
        tp, tc, tna, tnn, tfams = [], [], [], [], []
        for (panel, fam), rows in sorted(by_q.items()):
            def sc(r):
                if m_name == "dc_sub_1.0":
                    return float(r["bilateral_subspace"]) + 1.0 * max(0.0, float(r["dir_energy_asym"]))
                if m_name == "dc_sub_1.5":
                    return float(r["bilateral_subspace"]) + 1.5 * max(0.0, float(r["dir_energy_asym"]))
                return float(r[m_name])
            p_sc = next(sc(r) for r in rows if r["category"] == "P_120")
            c_sc = next(sc(r) for r in rows if r["category"] == "C_120")
            na = max(sc(r) for r in rows if r["category"] not in ("P_120", "C_120"))
            nn = max(sc(r) for r in rows if not r["category"].startswith("I") and r["category"] not in ("P_120", "C_120"))
            if panel == "cal":
                cal_all.append(na)
                cal_noi.append(nn)
            else:
                tp.append(p_sc); tc.append(c_sc); tna.append(na); tnn.append(nn); tfams.append(fam)
        # Note: n_cal = 8 independent CAL families -> max corresponds to split conformal alpha = 1/(8+1) = 11.1%
        tau_all = float(max(cal_all))
        tau_noi = float(max(cal_noi))
        tp, tc, tna, tnn = map(np.array, (tp, tc, tna, tnn))
        met_all = open_set_with_cluster_ci(tp, tna, tfams)
        met_c_all = open_set_with_cluster_ci(tc, tna, tfams)
        out[m_name] = {
            "n_cal": len(cal_all),
            "cal_max_conformal_alpha": 1.0 / (len(cal_all) + 1),
            "tau_all": tau_all,
            "tau_noi": tau_noi,
            "vs_all80": {
                "P_open_set": met_all,
                "C_open_set": met_c_all,
                "P_rec": int(np.sum(tp > tau_all)),
                "C_rec": int(np.sum(tc > tau_all)),
                "FPIR": int(np.sum(tna > tau_all)),
            },
            "vs_J_other": {
                "P_top1": int(np.sum(tp > tnn)),
                "P_rec": int(np.sum(tp > tau_noi)),
                "C_rec": int(np.sum(tc > tau_noi)),
                "FPIR": int(np.sum(tnn > tau_noi)),
            },
        }
    return out


def main():
    res = {
        "r46": audit_r46(),
        "r47": audit_r47(),
        "r32": audit_r32(),
    }
    pub_path = RES / "public_full_dc_sub.json"
    if pub_path.exists():
        res["public_full"] = json.loads(pub_path.read_text(encoding="utf-8"))
    (RES / "audit_conformal_stats.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== AUDIT SUMMARY ===")
    for k in ("dc_sub_0.0", "dc_sub_1.0", "dc_sub_1.5"):
        ca = res["r46"]["conformal_audit"][k]
        b = ca["branches"]["I3"]
        print(f"R46 {k} | fam_max tau={ca['tau_family_max_alpha7_7']:.4f} (alpha=7.7%) | "
              f"I3 pooled(120q): AUC={b['pooled_ancestor']['auc']:.4f} {b['pooled_ancestor']['auc_ci95']} "
              f"FNIR@1%={b['pooled_ancestor']['fnir@fpir1']:.3f} FNIR@5%={b['pooled_ancestor']['fnir@fpir5']:.3f} | "
              f"P_rec={b['at_tau_family_max']['P_rec']}/120 C_rec={b['at_tau_family_max']['C_rec']}/120 "
              f"FPIR={b['at_tau_family_max']['FPIR']}/120 (fam_FPIR={b['at_tau_family_max']['family_max_FPIR']}/60)")
    print("--- R32 (n_cal=8, n_test=16, 80-cand incl I0) ---")
    for m, v in res["r32"].items():
        va = v["vs_all80"]
        print(f"  {m:18s}: P_AUC={va['P_open_set']['auc']:.4f} {va['P_open_set']['auc_ci95']} "
              f"P_Top1={va['P_open_set']['top1']:.3f} FNIR@5%={va['P_open_set']['fnir@fpir5']:.3f} "
              f"P_Rec={va['P_rec']}/16 C_Rec={va['C_rec']}/16 FPIR={va['FPIR']}/16")


if __name__ == "__main__":
    main()

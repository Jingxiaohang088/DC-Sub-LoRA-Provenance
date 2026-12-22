"""v8 CPU Audit: Complete Candidate-Level Decision Routing Confusion Matrix & Bilateral vs. Output-Only Analysis.

Computes exact candidate-level routing (Upstream A_anc, Downstream A_desc, Abstain) across
ALL candidate roles (True Ancestor P/C, Hard/Collateral Sibling, Unrelated Distractor, Reverse Descendant)
at frozen CAL-max thresholds, using archived verified score matrices with zero GPU retraining.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision")
RES = ROOT / "results"
R44 = Path(r"G:\LoRA_相关实验\44_输出主方向与指纹范围复验_20261123")


def route_counts(scores, asyms, tau: float):
    """Return dict of counts routed to A_anc, A_desc, raw A(q), Abstain."""
    n = len(scores)
    anc = 0
    desc = 0
    abst = 0
    for sc, da in zip(scores, asyms):
        if sc > tau:
            if da >= 0.0:
                anc += 1
            else:
                desc += 1
        else:
            abst += 1
    return {
        "n": n,
        "raw_referred": anc + desc,
        "A_anc": anc,
        "A_desc": desc,
        "abstain": abst,
        "raw_pct": round(100.0 * (anc + desc) / max(n, 1), 3),
        "A_anc_pct": round(100.0 * anc / max(n, 1), 3),
        "A_desc_pct": round(100.0 * desc / max(n, 1), 3),
        "abstain_pct": round(100.0 * abst / max(n, 1), 3),
    }


def audit_public(arch: str):
    npz = np.load(RES / f"v7_public_matrices_{arch}.npz", allow_pickle=True)
    inv = json.loads((R44 / arch / "库存与标签.json").read_text(encoding="utf-8"))
    qids = [str(x) for x in npz["qids"]]
    cids = [str(x) for x in npz["cids"]]
    q_map = {q: i for i, q in enumerate(qids)}
    c_map = {c: j for j, c in enumerate(cids)}
    dc_mat = npz["dc_k4"]
    asym_mat = npz["asym_k4"]
    bi_mat = npz["bi_k4"]

    # Exact frozen CAL-max threshold on empty CAL queries
    cal_neg_max = []
    for case in inv:
        if case["panel"] == "CAL" and case["scene"] == "empty":
            qi = q_map[case["query"]]
            c_idx = [c_map[c] for c in case["candidates"]]
            cal_neg_max.append(float(np.max(dc_mat[qi, c_idx])))
    tau = float(max(cal_neg_max))

    # Candidate-level routing in CP coexistence gallery (all 150/80 test queries x 200/100 cands)
    by_role_sc = defaultdict(list)
    by_role_da = defaultdict(list)
    for case in inv:
        if case["panel"] == "TEST" and case["scene"] == "CP":
            qi = q_map[case["query"]]
            # Identify P vs C in truth (truth has 2 ids; check family prefix or C/P label)
            truth = list(case["truth"])
            # In inventory, truth ids contain '_P' / '_C' or 'orig' / 'stage1'
            p_set, c_set = set(), set()
            for t in truth:
                if "_C" in t or "child" in t.lower() or "stage1" in t.lower() or t.endswith("C") or "_mid" in t:
                    c_set.add(t)
                else:
                    p_set.add(t)
            # Fallback if naming doesn't match: check P-only and C-only scenes for same query!
            if len(p_set) != 1 or len(c_set) != 1:
                p_set = set()
                c_set = set()
                for c2 in inv:
                    if c2["panel"] == "TEST" and c2["query"] == case["query"]:
                        if c2["scene"] == "P":
                            p_set = set(c2["truth"])
                        elif c2["scene"] == "C":
                            c_set = set(c2["truth"])
            for cand in case["candidates"]:
                ci = c_map[cand]
                sc = float(dc_mat[qi, ci])
                da = float(asym_mat[qi, ci])
                if cand in p_set:
                    role = "True_P"
                elif cand in c_set:
                    role = "True_C"
                else:
                    role = "Unrelated_Distractor"
                by_role_sc[role].append(sc)
                by_role_da[role].append(da)

    # Empty-gallery query-level FPIR broken down into raw / A_anc / A_desc
    q_raw_fp = 0
    q_anc_fp = 0
    q_desc_fp = 0
    n_empty = 0
    for case in inv:
        if case["panel"] == "TEST" and case["scene"] == "empty":
            n_empty += 1
            qi = q_map[case["query"]]
            c_idx = [c_map[c] for c in case["candidates"]]
            scs = dc_mat[qi, c_idx]
            das = asym_mat[qi, c_idx]
            referred = [(float(s), float(d)) for s, d in zip(scs, das) if s > tau]
            if referred:
                q_raw_fp += 1
            if any(d >= 0.0 for _, d in referred):
                q_anc_fp += 1
            if any(d < 0.0 for _, d in referred):
                q_desc_fp += 1

    return {
        "tau": tau,
        "n_cal": len(cal_neg_max),
        "CP_candidate_routing": {
            role: route_counts(by_role_sc[role], by_role_da[role], tau)
            for role in ("True_P", "True_C", "Unrelated_Distractor")
        },
        "empty_query_FPIR": {
            "n_queries": n_empty,
            "raw_A_q": f"{q_raw_fp}/{n_empty}",
            "upstream_A_anc": f"{q_anc_fp}/{n_empty}",
            "downstream_A_desc_false": f"{q_desc_fp}/{n_empty}",
        },
    }


def audit_hardsib60():
    rows = list(csv.DictReader((RES / "r46_dc_sub_raw.csv").open(encoding="utf-8")))
    cal_by_f = defaultdict(list)
    for r in rows:
        if r["split"] == "CAL" and r["role"] in ("I120", "I600"):
            sc = float(r["bilateral_subspace"]) + max(0.0, float(r["dir_energy_asym"]))
            cal_by_f[r["family_id"]].append(sc)
    tau = max(max(v) for v in cal_by_f.values())

    by_role_sc = defaultdict(list)
    by_role_da = defaultdict(list)
    # Forward queries (D120 & D600 querying P, C, I120/I600, J120/J600)
    # Reverse queries (P querying its own descendant D120 & D600):
    #   S_bi(P, D) = S_bi(D, P), Delta_dir(D -> P) = -Delta_dir(P -> D)
    #   so S_DCA(P, D) = S_bi(D, P) + max(0, -Delta_dir(P -> D))
    for r in rows:
        if r["split"] != "TEST":
            continue
        sbi = float(r["bilateral_subspace"])
        da = float(r["dir_energy_asym"])
        sc = sbi + max(0.0, da)
        role = r["role"]
        if role == "P":
            by_role_sc["True_P"].append(sc)
            by_role_da["True_P"].append(da)
            # Reverse query: older P querying D_t
            da_rev = -da
            sc_rev = sbi + max(0.0, da_rev)
            by_role_sc["Reverse_Descendant_D"].append(sc_rev)
            by_role_da["Reverse_Descendant_D"].append(da_rev)
            step_lbl = f"Reverse_Descendant_D{r['D_step']}"
            by_role_sc[step_lbl].append(sc_rev)
            by_role_da[step_lbl].append(da_rev)
        elif role == "C":
            by_role_sc["True_C"].append(sc)
            by_role_da["True_C"].append(da)
        elif role in ("I120", "I600"):
            by_role_sc["Hard_Sibling_I3"].append(sc)
            by_role_da["Hard_Sibling_I3"].append(da)
        elif role in ("J120", "J600"):
            by_role_sc["DiffInit_Sibling_J3"].append(sc)
            by_role_da["DiffInit_Sibling_J3"].append(da)

    # Query-level empty FPIR on I3 (120 queries)
    by_q = defaultdict(list)
    for r in rows:
        if r["split"] == "TEST" and r["role"] in ("I120", "I600"):
            sbi = float(r["bilateral_subspace"])
            da = float(r["dir_energy_asym"])
            by_q[(r["family_id"], r["D_step"])].append((sbi + max(0.0, da), da))
    q_raw = sum(1 for v in by_q.values() if any(s > tau for s, _ in v))
    q_anc = sum(1 for v in by_q.values() if any(s > tau and d >= 0 for s, d in v))
    q_desc = sum(1 for v in by_q.values() if any(s > tau and d < 0 for s, d in v))

    return {
        "tau": tau,
        "candidate_routing": {
            role: route_counts(by_role_sc[role], by_role_da[role], tau)
            for role in ("True_P", "True_C", "Hard_Sibling_I3", "DiffInit_Sibling_J3",
                         "Reverse_Descendant_D", "Reverse_Descendant_D120", "Reverse_Descendant_D600")
        },
        "empty_query_FPIR_I3": {
            "n_queries": len(by_q),
            "raw_A_q": f"{q_raw}/{len(by_q)}",
            "upstream_A_anc": f"{q_anc}/{len(by_q)}",
            "downstream_A_desc_false": f"{q_desc}/{len(by_q)}",
        },
    }


def audit_hiddenstep80():
    rows = list(csv.DictReader((RES / "r32_hidden_steps_scores.csv").open(encoding="utf-8")))
    cal_by_f = defaultdict(list)
    for r in rows:
        if r["panel"] == "cal" and r["category"] not in ("P_120", "C_120"):
            sc = float(r["bilateral_subspace"]) + max(0.0, float(r["dir_energy_asym"]))
            cal_by_f[r["family"]].append(sc)
    tau = max(max(v) for v in cal_by_f.values())

    by_role_sc = defaultdict(list)
    by_role_da = defaultdict(list)
    fp_details = []
    by_q_neg = defaultdict(list)

    for r in rows:
        if r["panel"] == "cal":
            continue
        sc = float(r["bilateral_subspace"]) + max(0.0, float(r["dir_energy_asym"]))
        da = float(r["dir_energy_asym"])
        cat = r["category"]
        if cat == "P_120":
            role = "True_P"
        elif cat == "C_120":
            role = "True_C"
        elif cat == "other_family":
            role = "Unrelated_Distractor"
        else:
            role = "SameFamily_Sibling"
        by_role_sc[role].append(sc)
        by_role_da[role].append(da)
        if role not in ("True_P", "True_C"):
            by_q_neg[r["family"]].append((sc, da, cat))
            if sc > tau:
                fp_details.append({
                    "family": r["family"],
                    "cand_family": r["cand_family"],
                    "category": cat,
                    "cand_role": r["cand_role"],
                    "step": r["step"],
                    "S_DCA": round(sc, 6),
                    "Delta_dir": round(da, 6),
                    "routed_to": "A_anc" if da >= 0 else "A_desc",
                })

    q_raw = sum(1 for v in by_q_neg.values() if any(s > tau for s, _, _ in v))
    q_anc = sum(1 for v in by_q_neg.values() if any(s > tau and d >= 0 for s, d, _ in v))
    q_desc = sum(1 for v in by_q_neg.values() if any(s > tau and d < 0 for s, d, _ in v))

    return {
        "tau": tau,
        "candidate_routing": {
            role: route_counts(by_role_sc[role], by_role_da[role], tau)
            for role in ("True_P", "True_C", "SameFamily_Sibling", "Unrelated_Distractor")
        },
        "empty_query_FPIR": {
            "n_queries": len(by_q_neg),
            "raw_A_q": f"{q_raw}/{len(by_q_neg)}",
            "upstream_A_anc": f"{q_anc}/{len(by_q_neg)}",
            "downstream_A_desc_false": f"{q_desc}/{len(by_q_neg)}",
        },
        "false_positive_details": fp_details,
    }


def audit_collat15():
    rows = list(csv.DictReader((RES / "v7_collat15_raw.csv").open(encoding="utf-8")))
    # Frozen HardSib-60 tau
    r46_rows = list(csv.DictReader((RES / "r46_dc_sub_raw.csv").open(encoding="utf-8")))
    cal_by_f = defaultdict(list)
    for r in r46_rows:
        if r["split"] == "CAL" and r["role"] in ("I120", "I600"):
            cal_by_f[r["family_id"]].append(float(r["bilateral_subspace"]) + max(0.0, float(r["dir_energy_asym"])))
    tau_frozen = max(max(v) for v in cal_by_f.values())

    # Frozen routing across all 3 steps pooled (45 queries)
    by_role_sc = defaultdict(list)
    by_role_da = defaultdict(list)
    for r in rows:
        sc = float(r["dc_sub_1.0"])
        da = float(r["dir_energy_asym"])
        by_role_sc[r["role"]].append(sc)
        by_role_da[r["role"]].append(da)

    # Also collateral-aware LOFO routing per step pooled across all 45 queries
    fams = sorted({r["family"] for r in rows})
    by_fs = defaultdict(dict)
    for r in rows:
        by_fs[(r["family"], int(r["D1_step"]))][r["role"]] = (float(r["dc_sub_1.0"]), float(r["dir_energy_asym"]))

    lofo_sc = defaultdict(list)
    lofo_da = defaultdict(list)
    lofo_tau = {}
    # Pooled cross-step LOFO per family
    for f in fams:
        other_neg = []
        for f2 in fams:
            if f2 == f:
                continue
            for st in (120, 360, 600):
                for neg_r in ("C2", "D2", "U"):
                    other_neg.append(by_fs[(f2, st)][neg_r][0])
        lofo_tau[f] = max(other_neg)

    lofo_counts = defaultdict(lambda: {"n": 0, "A_anc": 0, "A_desc": 0, "abstain": 0})
    for f in fams:
        tf = lofo_tau[f]
        for st in (120, 360, 600):
            for role in ("P", "C1", "C2", "D2", "U"):
                sc, da = by_fs[(f, st)][role]
                d = lofo_counts[role]
                d["n"] += 1
                if sc > tf:
                    if da >= 0.0:
                        d["A_anc"] += 1
                    else:
                        d["A_desc"] += 1
                else:
                    d["abstain"] += 1

    return {
        "tau_frozen": tau_frozen,
        "frozen_pooled_45q": {
            role: route_counts(by_role_sc[role], by_role_da[role], tau_frozen)
            for role in ("P", "C1", "C2", "D2", "U")
        },
        "lofo_pooled_45q": dict(lofo_counts),
    }


def main():
    out = {
        "Pub-SD15": audit_public("sd15"),
        "Pub-SDXL": audit_public("sdxl"),
        "HardSib-60": audit_hardsib60(),
        "HiddenStep-80": audit_hiddenstep80(),
        "Collat-15": audit_collat15(),
    }
    out_path = RES / "v8_candidate_routing_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

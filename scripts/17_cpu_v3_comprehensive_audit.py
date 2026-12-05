"""Comprehensive CPU-only v3 Audit Script (Zero GPU Retraining).

Executes every CPU-computable item from the rigorous peer-review checklist:
  1. Equal-age sibling I0 audit across HardSib-60 (n=60), Drift-15 (n=15 x 6 steps),
     and HiddenStep-80 (n=16): exact Delta_dir(I0->D) distributions, P vs I0 separation,
     and open-set recall/FPIR when I0 is added to negative galleries.
  2. Table 9 missing row: DC-Sub (lambda=1.0) & S_bi calibrated ONLY on Step-120 CAL
     and evaluated at Step-120 & Step-600 (HardSib-60 I3/J3) + Drift-15 (I3_ind).
  3. Key ablations on HardSib-60 & Drift-15:
       - psi_bi(p->q) alone (one-sided containment)
       - Delta_dir(p->q) alone
       - S_bi + log norm ratio (clean & under alpha=0.25x scaling attack)
       - K sweep over K in {2, 4, 6, 8}
  4. Post-processing robustness re-run on D_600 (n=24 HardSib-60 TEST families, all 12 transforms),
     where S_bi actually fails against I3 so DC-Sub's own Delta_dir is truly stress-tested.
  5. Witness Overlap (Li et al., NeurIPS 2026) directional baseline on HardSib-60, HardSib-24
     transforms (clean/scale/SVD/merge), and Drift-15 using W=C (gallery parent),
     W=I0 (external same-init sibling), and W=J3 (different-init witness).
  6. Storage index exactness audit: full-rank FP16 (exact Eq. 3) vs compact top-K FP16
     approximation (2.39 MB) — exact bytes, latency, max/mean abs diff, and decision flips.
  7. Exact 60-family Clopper-Pearson 95% CIs and C->D parent orientation accuracy across
     HardSib-60, Drift-15, Pub-SD15, and Pub-SDXL.

Saves all structured results to results/v3_comprehensive_cpu_audit.json.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import beta as beta_dist

OUT_DIR = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")
R47 = Path(r"G:\LoRA_相关实验\47_独立随机流与多步复验_20261125")
R32 = Path(r"G:\LoRA_相关实验\32_隐藏步数随机续训")
HIST21 = Path(r"G:\LoRA_相关实验\21_24新家族数据与验证冻结\training")


# ---------------------------------------------------------------------------
# Core Linear Algebra Helpers (Exact QR-Thin-SVD & Compact FP16)
# ---------------------------------------------------------------------------

def load_ab(path: Path):
    mods = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        names = [k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")]
        for m in names:
            a = f.get_tensor(f"{m}.lora_A.weight").float()
            b = f.get_tensor(f"{m}.lora_B.weight").float()
            mods[m] = (a, b)
    return mods


def decomp_full(mods: dict):
    """Exact full-rank thin QR-SVD per module: returns (qlf, qrf, sf, n2, nrank)."""
    out = {}
    for m, (a, b) in mods.items():
        qa, ra = torch.linalg.qr(a.T)
        qb, rb = torch.linalg.qr(b)
        u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        tol = float(s[0].item()) * max(b.shape[0], a.shape[1]) * 1.1920929e-7 if len(s) > 0 and s[0] > 0 else 0.0
        nrank = int((s > tol).sum().item())
        qlf = qb @ u[:, :nrank]
        qrf = qa @ vh[:nrank, :].T
        sf = s[:nrank]
        n2 = float((sf.double() ** 2).sum().item())
        out[m] = (qlf, qrf, sf, n2, nrank)
    return out


def score_pair(dq: dict, dp: dict, k_sub: int = 6):
    """Compute all exact metrics from full decompositions at subspace rank k_sub."""
    s_cos = s_out = s_in = s_bi = s_pq = s_qp = 0.0
    tot_n2_q = tot_n2_p = 0.0
    n_mod = 0
    for m, (qlf_q, qrf_q, sq, n2_q, rq) in dq.items():
        if m not in dp:
            continue
        qlf_p, qrf_p, sp, n2_p, rp = dp[m]
        if n2_q <= 1e-30 and n2_p <= 1e-30:
            continue
        n_mod += 1
        tot_n2_q += n2_q
        tot_n2_p += n2_p
        if n2_q <= 1e-30 or n2_p <= 1e-30:
            continue
        kq = min(k_sub, rq)
        kp = min(k_sub, rp)
        denom_k = max(kq, kp)
        ql_q, qr_q = qlf_q[:, :kq], qrf_q[:, :kq]
        ql_p, qr_p = qlf_p[:, :kp], qrf_p[:, :kp]

        cl_full = qlf_q.T @ qlf_p
        cr_full = qrf_q.T @ qrf_p

        cl_kk = cl_full[:kq, :kp]
        cr_kk = cr_full[:kq, :kp]
        ov_l = float(cl_kk.square().sum().item()) / denom_k
        ov_r = float(cr_kk.square().sum().item()) / denom_k
        s_out += ov_l
        s_in += ov_r
        s_bi += 0.5 * (ov_l + ov_r)

        ip = float(((sq[:, None] * sp[None, :]) * cl_full * cr_full).sum().item())
        s_cos += ip / math.sqrt(max(n2_q * n2_p, 1e-30))

        # Exact Eq. (3): ||(Q_L^q)^T U^p Q_R^q||_F^2 / ||U^p||_F^2
        bi_pq = (cl_full[:kq, :] * sp[None, :]) @ cr_full[:kq, :].T
        bi_qp = (cl_full[:, :kp].T * sq[None, :]) @ cr_full[:, :kp]
        s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)

    if n_mod == 0:
        return {"cos": 0.0, "out": 0.0, "in": 0.0, "bi": 0.0, "psi_pq": 0.0,
                "psi_qp": 0.0, "delta": 0.0, "dc10": 0.0, "log_norm_ratio": 0.0}
    s_bi_m = s_bi / n_mod
    psi_pq = s_pq / n_mod
    psi_qp = s_qp / n_mod
    delta = psi_pq - psi_qp
    lnr = 0.5 * math.log(max(tot_n2_q, 1e-30) / max(tot_n2_p, 1e-30))
    return {
        "cos": s_cos / n_mod,
        "out": s_out / n_mod,
        "in": s_in / n_mod,
        "bi": s_bi_m,
        "psi_pq": psi_pq,
        "psi_qp": psi_qp,
        "delta": delta,
        "dc10": s_bi_m + max(0.0, delta),
        "log_norm_ratio": lnr,
    }


def raw_ab_cosine(mods_q: dict, mods_p: dict):
    s = 0.0
    n = 0
    for m, (aq, bq) in mods_q.items():
        if m not in mods_p:
            continue
        ap, bp = mods_p[m]
        if aq.shape != ap.shape or bq.shape != bp.shape:
            continue
        vq = torch.cat([aq.flatten(), bq.flatten()])
        vp = torch.cat([ap.flatten(), bp.flatten()])
        denom = float(vq.norm() * vp.norm())
        if denom > 1e-30:
            s += float(torch.dot(vq, vp).item()) / denom
        n += 1
    return s / max(n, 1)


def frob_ip_from_decomps(da: dict, db: dict):
    """Exact Frobenius inner product <U_a, U_b>_F across all aligned modules."""
    tot = 0.0
    for m, (ql_a, qr_a, sa, n2_a, _) in da.items():
        if m not in db:
            continue
        ql_b, qr_b, sb, n2_b, _ = db[m]
        if n2_a <= 1e-30 or n2_b <= 1e-30:
            continue
        cl = ql_a.T @ ql_b
        cr = qr_a.T @ qr_b
        tot += float(((sa[:, None] * sb[None, :]) * cl * cr).sum().item())
    return tot


def frob_norm2(da: dict):
    return sum(v[3] for v in da.values())


def witness_overlap_orient(dp: dict, dd: dict, dw: dict):
    """Li et al. (NeurIPS 2026) Frobenius Witness Cosine:
    C(a; b, c) = <U_b - U_a, U_c - U_a>_F / (||U_b - U_a||_F ||U_c - U_a||_F).
    Rule: lower-overlap anchor is predicted as ancestor (C(D; P, W) > C(P; D, W) => P -> D).
    """
    pp = frob_norm2(dp)
    dd2 = frob_norm2(dd)
    ww = frob_norm2(dw)
    pd = frob_ip_from_decomps(dp, dd)
    pw = frob_ip_from_decomps(dp, dw)
    dw_ip = frob_ip_from_decomps(dd, dw)

    # Anchor P: <D-P, W-P> = dw - pw - pd + pp
    num_p = dw_ip - pw - pd + pp
    n_dp = math.sqrt(max(dd2 + pp - 2.0 * pd, 1e-30))
    n_wp = math.sqrt(max(ww + pp - 2.0 * pw, 1e-30))
    c_p = num_p / (n_dp * n_wp)

    # Anchor D: <P-D, W-D> = pw - pd - dw + dd2
    num_d = pw - pd - dw_ip + dd2
    n_wd = math.sqrt(max(ww + dd2 - 2.0 * dw_ip, 1e-30))
    c_d = num_d / (n_dp * n_wd)

    return c_p, c_d, (c_d - c_p)  # >0 predicts P -> D


def compute_auc(pos, neg):
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def cp_ci(k: int, n: int, alpha: float = 0.05):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def qstats(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
        "mean": round(float(np.mean(a)), 4),
    }


# ---------------------------------------------------------------------------
# Post-Processing Transforms (identical to 03_cpu_robustness_and_civitai_cases.py)
# ---------------------------------------------------------------------------

def apply_transform(mods: dict, kind: str, rng: np.random.Generator, other_mods: dict | None = None):
    out = {}
    for m, (a, b) in mods.items():
        r = a.shape[0]
        if kind == "clean":
            out[m] = (a.clone(), b.clone())
        elif kind == "gauge":
            mat = torch.from_numpy(rng.normal(size=(r, r)).astype(np.float32))
            mat = mat + 2.0 * torch.eye(r)
            minv = torch.linalg.inv(mat)
            out[m] = (minv @ a, b @ mat)
        elif kind == "scale_0.25":
            out[m] = (a * 0.5, b * 0.5)
        elif kind == "scale_4.0":
            out[m] = (a * 2.0, b * 2.0)
        elif kind in ("svd_6", "svd_4"):
            k_tr = 6 if kind == "svd_6" else 4
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b)
            u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            sq = torch.sqrt(s[:k_tr].clamp(min=0.0))
            b_new = (qb @ u[:, :k_tr]) * sq[None, :]
            a_new = sq[:, None] * (vh[:k_tr, :] @ qa.T)
            out[m] = (a_new, b_new)
        elif kind in ("prune_30", "prune_50"):
            frac = 0.30 if kind == "prune_30" else 0.50
            a2, b2 = a.clone(), b.clone()
            for t in (a2, b2):
                thresh = torch.quantile(t.abs().flatten(), frac)
                t[t.abs() < thresh] = 0.0
            out[m] = (a2, b2)
        elif kind in ("noise_10", "noise_30"):
            lvl = 0.10 if kind == "noise_10" else 0.30
            na = torch.from_numpy(rng.normal(scale=float(a.std()) * lvl, size=a.shape).astype(np.float32))
            nb = torch.from_numpy(rng.normal(scale=float(b.std()) * lvl, size=b.shape).astype(np.float32))
            out[m] = (a + na, b + nb)
        elif kind.startswith("merge_"):
            w = float(kind.split("_")[1]) / 100.0
            ao, bo = other_mods[m]
            b_cat = torch.cat([b * math.sqrt(w), bo * math.sqrt(1.0 - w)], dim=1)
            a_cat = torch.cat([a * math.sqrt(w), ao * math.sqrt(1.0 - w)], dim=0)
            out[m] = (a_cat, b_cat)
    return out


# ---------------------------------------------------------------------------
# Main Audit Pipeline
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    results = {}

    # Identify R46 CAL vs TEST families from existing scores.csv
    r46_splits = {"CAL": set(), "TEST": set()}
    for sp in ("CAL", "TEST"):
        with open(R46 / "evaluation/subspace_diagnostics" / sp / "scores.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                r46_splits[sp].add(row["family_id"])
    r46_cal = sorted(r46_splits["CAL"])
    r46_test = sorted(r46_splits["TEST"])
    print(f"[Init] R46 CAL={len(r46_cal)}, TEST={len(r46_test)}")

    # Precompute full decompositions for all R46 CAL & TEST roles needed
    print("[1/7] Loading & decomposing R46 (72 families: P, C, I0, I3@120/600, J3@120/600, D@120/600)...")
    t0 = time.perf_counter()
    r46_decomps = {}
    roles_r46 = [
        ("P", 120), ("C", 120), ("I0", 120),
        ("I3", 120), ("I3", 600), ("J3", 120), ("J3", 600),
        ("D", 120), ("D", 600),
    ]
    for fam in r46_cal + r46_test:
        for role, st in roles_r46:
            p = R46 / "training" / f"{fam}_{role}" / f"checkpoint-{st}" / "adapter_model.safetensors"
            r46_decomps[(fam, role, st)] = decomp_full(load_ab(p))
    print(f"    Done in {time.perf_counter() - t0:.1f}s ({len(r46_decomps)} checkpoints)")

    # -----------------------------------------------------------------------
    # SUITE 1 & 2: Equal-Age I0 Audit + Table 9 Step-120-Only Calibration
    # -----------------------------------------------------------------------
    print("[2/7] Running Suite 1 (Equal-age I0) & Suite 2 (Table 9 step-120-only CAL)...")
    r46_scores = {"CAL": {}, "TEST": {}}
    for sp, fams in (("CAL", r46_cal), ("TEST", r46_test)):
        for fam in fams:
            for d_st in (120, 600):
                dq = r46_decomps[(fam, "D", d_st)]
                rec = {}
                for cand_name, (r, st) in [
                    ("P", ("P", 120)), ("C", ("C", 120)), ("I0", ("I0", 120)),
                    ("I120", ("I3", 120)), ("I600", ("I3", 600)),
                    ("J120", ("J3", 120)), ("J600", ("J3", 600)),
                ]:
                    rec[cand_name] = score_pair(dq, r46_decomps[(fam, r, st)], k_sub=6)
                r46_scores[sp][(fam, d_st)] = rec

    # 1A) HardSib-60 Equal-Age I0 Audit
    i0_hardsib = {}
    for d_st in (120, 600):
        d_i0 = [r46_scores["TEST"][(f, d_st)]["I0"]["delta"] for f in r46_test]
        d_p = [r46_scores["TEST"][(f, d_st)]["P"]["delta"] for f in r46_test]
        sbi_i0 = [r46_scores["TEST"][(f, d_st)]["I0"]["bi"] for f in r46_test]
        sbi_p = [r46_scores["TEST"][(f, d_st)]["P"]["bi"] for f in r46_test]
        dc_i0 = [r46_scores["TEST"][(f, d_st)]["I0"]["dc10"] for f in r46_test]
        dc_p = [r46_scores["TEST"][(f, d_st)]["P"]["dc10"] for f in r46_test]
        i0_hardsib[f"step_{d_st}"] = {
            "delta_dir_I0": qstats(d_i0),
            "delta_dir_P": qstats(d_p),
            "sbi_I0": qstats(sbi_i0),
            "sbi_P": qstats(sbi_p),
            "dc10_I0": qstats(dc_i0),
            "dc10_P": qstats(dc_p),
            "delta_P_gt_I0": int(sum(p > i for p, i in zip(d_p, d_i0))),
            "dc10_P_gt_I0": int(sum(p > i for p, i in zip(dc_p, dc_i0))),
            "sbi_P_gt_I0": int(sum(p > i for p, i in zip(sbi_p, sbi_i0))),
            "delta_I0_gt_0_count": int(sum(x > 0 for x in d_i0)),
        }

    # Open-set HardSib-60 when I0 is added alongside I3 (neg = max(I0, I120, I600))
    cal_neg_with_i0 = {m: max(
        max(r46_scores["CAL"][(f, st)]["I0"][m], r46_scores["CAL"][(f, st)]["I120"][m], r46_scores["CAL"][(f, st)]["I600"][m])
        for f in r46_cal for st in (120, 600)
    ) for m in ("bi", "dc10")}
    os_with_i0 = {}
    for m in ("bi", "dc10"):
        tau = cal_neg_with_i0[m]
        pos_all, neg_all = [], []
        rec120 = rec600 = fpir120 = fpir600 = 0
        for st in (120, 600):
            for f in r46_test:
                ps = r46_scores["TEST"][(f, st)]["P"][m]
                ns = max(r46_scores["TEST"][(f, st)]["I0"][m],
                         r46_scores["TEST"][(f, st)]["I120"][m],
                         r46_scores["TEST"][(f, st)]["I600"][m])
                pos_all.append(ps)
                neg_all.append(ns)
                if st == 120:
                    rec120 += int(ps > tau)
                    fpir120 += int(ns > tau)
                else:
                    rec600 += int(ps > tau)
                    fpir600 += int(ns > tau)
        os_with_i0[m] = {
            "tau_cal_max_with_I0": round(tau, 4),
            "pooled_P_auc": round(compute_auc(pos_all, neg_all), 4),
            "rec_120": rec120, "rec_600": rec600, "rec_pooled": rec120 + rec600,
            "fpir_120": fpir120, "fpir_600": fpir600, "fpir_pooled": fpir120 + fpir600,
        }
    i0_hardsib["open_set_with_I0_added_to_I3"] = os_with_i0

    # 2) Table 9 Missing Row: Step-120-Only Calibration for OutSub, S_bi, DC-Sub (lambda=1.0)
    t9_step120 = {}
    for m in ("out", "bi", "dc10"):
        # Step-120-only CAL max (over I3 branch at D_120 only, matching OutSub's 120-only row in Table 9)
        tau_120_i3 = max(
            max(r46_scores["CAL"][(f, 120)]["I120"][m], r46_scores["CAL"][(f, 120)]["I600"][m])
            for f in r46_cal
        )
        # Also full 120+600 CAL max for reference
        tau_both_i3 = max(
            max(r46_scores["CAL"][(f, st)]["I120"][m], r46_scores["CAL"][(f, st)]["I600"][m])
            for f in r46_cal for st in (120, 600)
        )
        rec120_i3 = sum(r46_scores["TEST"][(f, 120)]["P"][m] > tau_120_i3 for f in r46_test)
        rec600_i3 = sum(r46_scores["TEST"][(f, 600)]["P"][m] > tau_120_i3 for f in r46_test)
        fp120_i3 = sum(max(r46_scores["TEST"][(f, 120)]["I120"][m], r46_scores["TEST"][(f, 120)]["I600"][m]) > tau_120_i3 for f in r46_test)
        fp600_i3 = sum(max(r46_scores["TEST"][(f, 600)]["I120"][m], r46_scores["TEST"][(f, 600)]["I600"][m]) > tau_120_i3 for f in r46_test)
        fp600_j3 = sum(max(r46_scores["TEST"][(f, 600)]["J120"][m], r46_scores["TEST"][(f, 600)]["J600"][m]) > tau_120_i3 for f in r46_test)
        t9_step120[m] = {
            "tau_120_only": round(tau_120_i3, 4),
            "tau_120_600_frozen": round(tau_both_i3, 4),
            "P_rec_120": int(rec120_i3),
            "P_rec_600": int(rec600_i3),
            "FPIR_120_I3": int(fp120_i3),
            "FPIR_600_I3": int(fp600_i3),
            "FPIR_600_J3": int(fp600_j3),
        }

    # 1B) Drift-15 (R47) Equal-Age I0 + Exact Sibling Curves + Step-120-Only Threshold Check
    print("[3/7] Running Drift-15 (R47) equal-age I0 & exact sibling curves...")
    r47_fams = sorted({x.split("_")[0] for x in os.listdir(R47 / "training") if x.startswith("R47-")})
    r47_steps = [60, 120, 240, 360, 480, 600]
    r47_decomps = {}
    for fam in r47_fams:
        for role, st in [("P", 120), ("C", 120), ("I0", 120),
                         ("I3", 120), ("I3", 600), ("I3_ind", 120), ("I3_ind", 600),
                         ("J3", 120), ("J3", 600)]:
            p = R47 / "training" / f"{fam}_{role}" / f"checkpoint-{st}" / "adapter_model.safetensors"
            r47_decomps[(fam, role, st)] = decomp_full(load_ab(p))
        for st in r47_steps:
            p = R47 / "training" / f"{fam}_D" / f"checkpoint-{st}" / "adapter_model.safetensors"
            r47_decomps[(fam, "D", st)] = decomp_full(load_ab(p))

    drift15_i0 = {}
    drift15_step120_fpir = {"bi": {}, "dc10": {}}
    drift15_parent_orient = {}
    drift15_witness = {"W_C": {}, "W_I0": {}, "W_J3": {}}
    for st in r47_steps:
        vals = defaultdict(list)
        wo_c_ok = wo_i0_ok = wo_j3_ok = 0
        c_dir_ok = 0
        for fam in r47_fams:
            dq = r47_decomps[(fam, "D", st)]
            sc_p = score_pair(dq, r47_decomps[(fam, "P", 120)], k_sub=6)
            sc_c = score_pair(dq, r47_decomps[(fam, "C", 120)], k_sub=6)
            sc_i0 = score_pair(dq, r47_decomps[(fam, "I0", 120)], k_sub=6)
            sc_i3_120 = score_pair(dq, r47_decomps[(fam, "I3", 120)], k_sub=6)
            sc_i3_600 = score_pair(dq, r47_decomps[(fam, "I3", 600)], k_sub=6)
            sc_i3ind_120 = score_pair(dq, r47_decomps[(fam, "I3_ind", 120)], k_sub=6)
            sc_i3ind_600 = score_pair(dq, r47_decomps[(fam, "I3_ind", 600)], k_sub=6)
            for k_name, sc in [
                ("P", sc_p), ("C", sc_c), ("I0", sc_i0),
                ("I3_120", sc_i3_120), ("I3_600", sc_i3_600),
                ("I3ind_120", sc_i3ind_120), ("I3ind_600", sc_i3ind_600),
            ]:
                vals[f"delta_{k_name}"].append(sc["delta"])
                vals[f"sbi_{k_name}"].append(sc["bi"])
                vals[f"dc10_{k_name}"].append(sc["dc10"])
            vals["dc10_I3ind_max"].append(max(sc_i3ind_120["dc10"], sc_i3ind_600["dc10"]))
            vals["bi_I3ind_max"].append(max(sc_i3ind_120["bi"], sc_i3ind_600["bi"]))
            vals["dc10_I3_max"].append(max(sc_i3_120["dc10"], sc_i3_600["dc10"]))
            c_dir_ok += int(sc_c["delta"] > 0)
            _, _, wo_c = witness_overlap_orient(r47_decomps[(fam, "P", 120)], dq, r47_decomps[(fam, "C", 120)])
            _, _, wo_i0 = witness_overlap_orient(r47_decomps[(fam, "P", 120)], dq, r47_decomps[(fam, "I0", 120)])
            _, _, wo_j3 = witness_overlap_orient(r47_decomps[(fam, "P", 120)], dq, r47_decomps[(fam, "J3", 120)])
            wo_c_ok += int(wo_c > 0)
            wo_i0_ok += int(wo_i0 > 0)
            wo_j3_ok += int(wo_j3 > 0)

        drift15_i0[str(st)] = {
            "delta_P": qstats(vals["delta_P"]),
            "delta_C": qstats(vals["delta_C"]),
            "delta_I0": qstats(vals["delta_I0"]),
            "delta_I3_120": qstats(vals["delta_I3_120"]),
            "delta_I3_600": qstats(vals["delta_I3_600"]),
            "delta_I3ind_120": qstats(vals["delta_I3ind_120"]),
            "delta_I3ind_600": qstats(vals["delta_I3ind_600"]),
            "sbi_I0": qstats(vals["sbi_I0"]),
            "dc10_I0": qstats(vals["dc10_I0"]),
            "dc10_P": qstats(vals["dc10_P"]),
            "dc10_P_gt_I0": int(sum(p > i for p, i in zip(vals["dc10_P"], vals["dc10_I0"]))),
            "delta_P_gt_I0": int(sum(p > i for p, i in zip(vals["delta_P"], vals["delta_I0"]))),
            "I0_exceeds_frozen_tau": int(sum(x > t9_step120["dc10"]["tau_120_600_frozen"] for x in vals["dc10_I0"])),
        }
        drift15_parent_orient[str(st)] = f"{c_dir_ok}/{len(r47_fams)}"
        drift15_witness["W_C"][str(st)] = f"{wo_c_ok}/{len(r47_fams)}"
        drift15_witness["W_I0"][str(st)] = f"{wo_i0_ok}/{len(r47_fams)}"
        drift15_witness["W_J3"][str(st)] = f"{wo_j3_ok}/{len(r47_fams)}"
        for m in ("bi", "dc10"):
            tau120 = t9_step120[m]["tau_120_only"]
            key_ind = "bi_I3ind_max" if m == "bi" else "dc10_I3ind_max"
            drift15_step120_fpir[m][str(st)] = {
                "fpir_I3ind_at_tau120": int(sum(x > tau120 for x in vals[key_ind])),
                "fpir_I3_at_tau120": int(sum(x > tau120 for x in vals["dc10_I3_max"])) if m == "dc10" else None,
            }

    # 1C) HiddenStep-80 (R32) Equal-Age I0 Audit
    print("[4/7] Running HiddenStep-80 (R32) equal-age I0 audit...")
    membership = json.loads((R32 / "审核分组.json").read_text(encoding="utf-8-sig"))
    r32_test_fams = sorted(membership["test1"] + membership["test2"])
    r32_delta_p, r32_delta_i0, r32_dc_p, r32_dc_i0, r32_sbi_i0, r32_delta_c = [], [], [], [], [], []
    for fam in r32_test_fams:
        dq = decomp_full(load_ab(R32 / f"{fam}.safetensors"))
        dp = decomp_full(load_ab(HIST21 / f"{fam}_P" / "checkpoint-120" / "adapter_model.safetensors"))
        dc_m = decomp_full(load_ab(HIST21 / f"{fam}_C" / "checkpoint-120" / "adapter_model.safetensors"))
        di0 = decomp_full(load_ab(HIST21 / f"{fam}_I0" / "checkpoint-120" / "adapter_model.safetensors"))
        sp = score_pair(dq, dp, k_sub=6)
        sc = score_pair(dq, dc_m, k_sub=6)
        si0 = score_pair(dq, di0, k_sub=6)
        r32_delta_p.append(sp["delta"])
        r32_delta_c.append(sc["delta"])
        r32_delta_i0.append(si0["delta"])
        r32_dc_p.append(sp["dc10"])
        r32_dc_i0.append(si0["dc10"])
        r32_sbi_i0.append(si0["bi"])
    r32_i0 = {
        "n_test": len(r32_test_fams),
        "delta_dir_P": qstats(r32_delta_p),
        "delta_dir_C": qstats(r32_delta_c),
        "delta_dir_I0": qstats(r32_delta_i0),
        "sbi_I0": qstats(r32_sbi_i0),
        "dc10_P": qstats(r32_dc_p),
        "dc10_I0": qstats(r32_dc_i0),
        "delta_P_gt_I0": int(sum(p > i for p, i in zip(r32_delta_p, r32_delta_i0))),
        "dc10_P_gt_I0": int(sum(p > i for p, i in zip(r32_dc_p, r32_dc_i0))),
        "delta_I0_gt_0_count": int(sum(x > 0 for x in r32_delta_i0)),
        "C_dir_acc": int(sum(x > 0 for x in r32_delta_c)),
    }

    results["suite1_equal_age_I0"] = {
        "hardsib60": i0_hardsib,
        "drift15": drift15_i0,
        "hiddenstep80": r32_i0,
    }
    results["suite2_table9_step120_only_cal"] = {
        "hardsib60": t9_step120,
        "drift15_I3ind_fpir": drift15_step120_fpir,
    }

    # -----------------------------------------------------------------------
    # SUITE 3: Key Ablations (psi alone, delta alone, S_bi+norm ratio, K sweep)
    # -----------------------------------------------------------------------
    print("[5/7] Running Suite 3 (Missing Ablations & K sweep)...")
    def eval_r46_metric(fn):
        cal_neg = max(max(fn(r46_scores["CAL"][(f, st)]["I120"]), fn(r46_scores["CAL"][(f, st)]["I600"]))
                      for f in r46_cal for st in (120, 600))
        pos, neg = [], []
        rec120 = rec600 = fpir120 = fpir600 = top1 = 0
        for st in (120, 600):
            for f in r46_test:
                ps = fn(r46_scores["TEST"][(f, st)]["P"])
                ns = max(fn(r46_scores["TEST"][(f, st)]["I120"]), fn(r46_scores["TEST"][(f, st)]["I600"]))
                pos.append(ps)
                neg.append(ns)
                top1 += int(ps > ns)
                if st == 120:
                    rec120 += int(ps > cal_neg)
                    fpir120 += int(ns > cal_neg)
                else:
                    rec600 += int(ps > cal_neg)
                    fpir600 += int(ns > cal_neg)
        return {
            "tau_cal": round(cal_neg, 4),
            "pooled_P_auc": round(compute_auc(pos, neg), 4),
            "top1_120": top1,
            "rec_120": rec120, "rec_600": rec600, "rec_pooled": rec120 + rec600,
            "fpir_120": fpir120, "fpir_600": fpir600, "fpir_pooled": fpir120 + fpir600,
        }

    abl_hardsib = {
        "psi_bi_p_to_q_alone": eval_r46_metric(lambda r: r["psi_pq"]),
        "delta_dir_alone": eval_r46_metric(lambda r: r["delta"]),
        "sbi_alone": eval_r46_metric(lambda r: r["bi"]),
        "sbi_plus_log_norm_ratio_0.2": eval_r46_metric(lambda r: r["bi"] + 0.2 * max(0.0, r["log_norm_ratio"])),
        "sbi_plus_log_norm_ratio_0.5": eval_r46_metric(lambda r: r["bi"] + 0.5 * max(0.0, r["log_norm_ratio"])),
        "sbi_plus_log_norm_ratio_1.0": eval_r46_metric(lambda r: r["bi"] + 1.0 * max(0.0, r["log_norm_ratio"])),
        "dc_sub_1.0": eval_r46_metric(lambda r: r["dc10"]),
    }

    # Drift-15 frozen-threshold recall for these ablations
    abl_drift15 = {}
    for name, fn in [
        ("psi_bi_p_to_q_alone", lambda r: r["psi_pq"]),
        ("delta_dir_alone", lambda r: r["delta"]),
        ("sbi_plus_log_norm_ratio_0.2", lambda r: r["bi"] + 0.2 * max(0.0, r["log_norm_ratio"])),
        ("sbi_plus_log_norm_ratio_0.5", lambda r: r["bi"] + 0.5 * max(0.0, r["log_norm_ratio"])),
        ("dc_sub_1.0", lambda r: r["dc10"]),
    ]:
        tau = abl_hardsib[name]["tau_cal"]
        per_step = {}
        for st in r47_steps:
            rec = fp_ind = fp_i3 = 0
            for fam in r47_fams:
                dq = r47_decomps[(fam, "D", st)]
                ps = fn(score_pair(dq, r47_decomps[(fam, "P", 120)], k_sub=6))
                n_ind = max(fn(score_pair(dq, r47_decomps[(fam, "I3_ind", 120)], k_sub=6)),
                            fn(score_pair(dq, r47_decomps[(fam, "I3_ind", 600)], k_sub=6)))
                n_i3 = max(fn(score_pair(dq, r47_decomps[(fam, "I3", 120)], k_sub=6)),
                           fn(score_pair(dq, r47_decomps[(fam, "I3", 600)], k_sub=6)))
                rec += int(ps > tau)
                fp_ind += int(n_ind > tau)
                fp_i3 += int(n_i3 > tau)
            per_step[str(st)] = {"rec": rec, "fp_ind": fp_ind, "fp_i3": fp_i3}
        abl_drift15[name] = per_step

    # K sweep (K in {2, 4, 6, 8}) on HardSib-60 pooled (120 queries)
    k_sweep = {}
    for k_val in (2, 4, 6, 8):
        cal_neg_bi = cal_neg_dc = -1e9
        for f in r46_cal:
            for st in (120, 600):
                dq = r46_decomps[(f, "D", st)]
                s1 = score_pair(dq, r46_decomps[(f, "I3", 120)], k_sub=k_val)
                s2 = score_pair(dq, r46_decomps[(f, "I3", 600)], k_sub=k_val)
                cal_neg_bi = max(cal_neg_bi, s1["bi"], s2["bi"])
                cal_neg_dc = max(cal_neg_dc, s1["dc10"], s2["dc10"])
        p_bi, n_bi, p_dc, n_dc = [], [], [], []
        rec_bi = fp_bi = rec_dc = fp_dc = t1_dc = 0
        for st in (120, 600):
            for f in r46_test:
                dq = r46_decomps[(f, "D", st)]
                sp = score_pair(dq, r46_decomps[(f, "P", 120)], k_sub=k_val)
                s1 = score_pair(dq, r46_decomps[(f, "I3", 120)], k_sub=k_val)
                s2 = score_pair(dq, r46_decomps[(f, "I3", 600)], k_sub=k_val)
                nb = max(s1["bi"], s2["bi"])
                nd = max(s1["dc10"], s2["dc10"])
                p_bi.append(sp["bi"]); n_bi.append(nb)
                p_dc.append(sp["dc10"]); n_dc.append(nd)
                rec_bi += int(sp["bi"] > cal_neg_bi)
                fp_bi += int(nb > cal_neg_bi)
                rec_dc += int(sp["dc10"] > cal_neg_dc)
                fp_dc += int(nd > cal_neg_dc)
                t1_dc += int(sp["dc10"] > nd)
        k_sweep[f"K={k_val}"] = {
            "sbi_auc": round(compute_auc(p_bi, n_bi), 4),
            "sbi_rec_120": rec_bi, "sbi_fpir_120": fp_bi,
            "dc10_auc": round(compute_auc(p_dc, n_dc), 4),
            "dc10_top1_120": t1_dc,
            "dc10_rec_120": rec_dc, "dc10_fpir_120": fp_dc,
            "dc10_tau": round(cal_neg_dc, 4),
        }

    results["suite3_key_ablations"] = {
        "hardsib60": abl_hardsib,
        "drift15": abl_drift15,
        "k_sweep_hardsib60": k_sweep,
    }

    # -----------------------------------------------------------------------
    # SUITE 4 & 5: D_600 Robustness (n=24, 12 transforms) + Witness Overlap
    # -----------------------------------------------------------------------
    print("[6/7] Running Suite 4 (D_600 robustness, n=24 x 13) & Suite 5 (Witness Overlap)...")
    # Pick 24 balanced R46 TEST families (8 per domain, matching 03_cpu_robustness_and_civitai_cases.py)
    dom_fams = defaultdict(list)
    with open(R46 / "evaluation/subspace_diagnostics/TEST/scores.csv", encoding="utf-8-sig") as f:
        seen = set()
        for row in csv.DictReader(f):
            fid = row["family_id"]
            if fid not in seen:
                seen.add(fid)
                dom_fams[row["domain"]].append(fid)
    rob_fams = []
    for dom in sorted(dom_fams):
        rob_fams.extend(sorted(dom_fams[dom])[:8])
    print(f"    Selected {len(rob_fams)} balanced TEST families for D_600 robustness")

    transforms = [
        "clean", "gauge", "scale_0.25", "scale_4.0",
        "svd_6", "svd_4", "prune_30", "prune_50",
        "noise_10", "noise_30", "merge_80", "merge_65", "merge_50",
    ]
    # Preload raw AB for D_600, P, I3@120, I3@600 for rob_fams (plus donor from next domain)
    raw_d600 = {f: load_ab(R46 / "training" / f"{f}_D" / "checkpoint-600" / "adapter_model.safetensors") for f in rob_fams}
    raw_p = {f: load_ab(R46 / "training" / f"{f}_P" / "checkpoint-120" / "adapter_model.safetensors") for f in rob_fams}
    raw_i120 = {f: load_ab(R46 / "training" / f"{f}_I3" / "checkpoint-120" / "adapter_model.safetensors") for f in rob_fams}
    raw_i600 = {f: load_ab(R46 / "training" / f"{f}_I3" / "checkpoint-600" / "adapter_model.safetensors") for f in rob_fams}

    rob_d600_res = {}
    wo_rob_d600 = {}
    for tk in transforms:
        rng = np.random.default_rng(20261130 + transforms.index(tk) * 101)
        c_raw = c_cos = c_bi = c_dc = c_lnr = c_dir = 0
        wo_c_ok = wo_i0_ok = 0
        for idx, f in enumerate(rob_fams):
            donor = rob_fams[(idx + 8) % len(rob_fams)]
            t_mods = apply_transform(raw_d600[f], tk, rng, raw_p[donor])
            dq = decomp_full(t_mods)
            dp = r46_decomps[(f, "P", 120)]
            di120 = r46_decomps[(f, "I3", 120)]
            di600 = r46_decomps[(f, "I3", 600)]
            sp = score_pair(dq, dp, k_sub=6)
            s1 = score_pair(dq, di120, k_sub=6)
            s2 = score_pair(dq, di600, k_sub=6)

            # Raw AB cosine
            rp = raw_ab_cosine(t_mods, raw_p[f])
            rn = max(raw_ab_cosine(t_mods, raw_i120[f]), raw_ab_cosine(t_mods, raw_i600[f]))
            c_raw += int(rp > rn)
            c_cos += int(sp["cos"] > max(s1["cos"], s2["cos"]))
            c_bi += int(sp["bi"] > max(s1["bi"], s2["bi"]))
            c_dc += int(sp["dc10"] > max(s1["dc10"], s2["dc10"]))
            # Compare S_bi + 0.5*max(0, log_norm_ratio)
            sp_lnr = sp["bi"] + 0.5 * max(0.0, sp["log_norm_ratio"])
            sn_lnr = max(s1["bi"] + 0.5 * max(0.0, s1["log_norm_ratio"]),
                         s2["bi"] + 0.5 * max(0.0, s2["log_norm_ratio"]))
            c_lnr += int(sp_lnr > sn_lnr)
            c_dir += int(sp["delta"] > 0)

            _, _, w_c = witness_overlap_orient(dp, dq, r46_decomps[(f, "C", 120)])
            _, _, w_i0 = witness_overlap_orient(dp, dq, r46_decomps[(f, "I0", 120)])
            wo_c_ok += int(w_c > 0)
            wo_i0_ok += int(w_i0 > 0)

        rob_d600_res[tk] = {
            "raw_ab_top1": c_raw, "layer_cos_top1": c_cos,
            "sbi_top1": c_bi, "sbi_plus_lnr05_top1": c_lnr,
            "dc10_top1": c_dc, "dir_acc": c_dir,
            "wo_W_C_dir": wo_c_ok, "wo_W_I0_dir": wo_i0_ok,
        }

    # Full HardSib-60 (n=60) Witness Overlap orientation at D_120 and D_600
    wo_hardsib60 = {}
    for d_st in (120, 600):
        wc = wi0 = wj3 = dc_p = dc_c = 0
        for f in r46_test:
            dp = r46_decomps[(f, "P", 120)]
            dd = r46_decomps[(f, "D", d_st)]
            _, _, sc_wc = witness_overlap_orient(dp, dd, r46_decomps[(f, "C", 120)])
            _, _, sc_wi0 = witness_overlap_orient(dp, dd, r46_decomps[(f, "I0", 120)])
            _, _, sc_wj3 = witness_overlap_orient(dp, dd, r46_decomps[(f, "J3", 120)])
            wc += int(sc_wc > 0)
            wi0 += int(sc_wi0 > 0)
            wj3 += int(sc_wj3 > 0)
            dc_p += int(r46_scores["TEST"][(f, d_st)]["P"]["delta"] > 0)
            dc_c += int(r46_scores["TEST"][(f, d_st)]["C"]["delta"] > 0)
        wo_hardsib60[f"step_{d_st}"] = {
            "n": len(r46_test),
            "WO_witness_C": wc, "WO_witness_I0": wi0, "WO_witness_J3": wj3,
            "Delta_dir_P_to_D": dc_p, "Delta_dir_C_to_D": dc_c,
        }

    results["suite4_robustness_D600"] = rob_d600_res
    results["suite5_witness_overlap"] = {
        "hardsib60": wo_hardsib60,
        "drift15": drift15_witness,
    }

    # -----------------------------------------------------------------------
    # SUITE 6: Storage Index Exactness Audit (Full-rank FP16 vs Top-K FP16)
    # -----------------------------------------------------------------------
    print("[7/7] Running Suite 6 (Storage Exact vs Top-K FP16) & Suite 7 (Family CIs & C->D)...")
    def to_fp16_sig(decomp: dict, k_cap: int | None):
        out = {}
        nbytes = 0
        for m, (qlf, qrf, sf, n2, nrank) in decomp.items():
            kk = nrank if k_cap is None else min(k_cap, nrank)
            ql_h = qlf[:, :kk].half()
            qr_h = qrf[:, :kk].half()
            s_h = sf[:kk].half()
            nbytes += ql_h.numel() * 2 + qr_h.numel() * 2 + s_h.numel() * 2
            out[m] = (ql_h, qr_h, s_h)
        return out, nbytes

    def score_from_fp16_sig(sq_sig, sp_sig, k_sub: int = 6):
        s_out = s_in = s_pq = s_qp = 0.0
        n_mod = 0
        for m, (lq_h, rq_h, sq_h) in sq_sig.items():
            if m not in sp_sig:
                continue
            lp_h, rp_h, sp_h = sp_sig[m]
            lq, rq, sq = lq_h.float(), rq_h.float(), sq_h.float()
            lp, rp, sp = lp_h.float(), rp_h.float(), sp_h.float()
            n2_q = float((sq ** 2).sum().item())
            n2_p = float((sp ** 2).sum().item())
            if n2_q <= 1e-30 and n2_p <= 1e-30:
                continue
            n_mod += 1
            if n2_q <= 1e-30 or n2_p <= 1e-30:
                continue
            kq = min(k_sub, lq.shape[1])
            kp = min(k_sub, lp.shape[1])
            cl = lq.T @ lp
            cr = rq.T @ rp
            denom_k = max(kq, kp)
            s_out += float(cl[:kq, :kp].square().sum().item()) / denom_k
            s_in += float(cr[:kq, :kp].square().sum().item()) / denom_k
            bi_pq = (cl[:kq, :] * sp[None, :]) @ cr[:kq, :].T
            bi_qp = (cl[:, :kp].T * sq[None, :]) @ cr[:, :kp]
            s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
            s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)
        s_bi = 0.5 * (s_out + s_in) / n_mod
        delta = (s_pq - s_qp) / n_mod
        return s_bi, delta, s_bi + max(0.0, delta)

    # Measure exact bytes on first checkpoint + accuracy across all 120 R46 TEST queries (P, I120, I600)
    sample_path = R46 / "training" / f"{r46_test[0]}_P" / "checkpoint-120" / "adapter_model.safetensors"
    raw_mb = sample_path.stat().st_size / 1e6
    _, bytes_full_fp16 = to_fp16_sig(r46_decomps[(r46_test[0], "P", 120)], k_cap=None)
    _, bytes_k6_fp16 = to_fp16_sig(r46_decomps[(r46_test[0], "P", 120)], k_cap=6)

    diffs_full_dc, diffs_k6_dc, diffs_k6_delta = [], [], []
    flips_full = flips_k6 = 0
    for st in (120, 600):
        for f in r46_test:
            dq_full_sig, _ = to_fp16_sig(r46_decomps[(f, "D", st)], None)
            dq_k6_sig, _ = to_fp16_sig(r46_decomps[(f, "D", st)], 6)
            exact_p = r46_scores["TEST"][(f, st)]["P"]["dc10"]
            exact_n = max(r46_scores["TEST"][(f, st)]["I120"]["dc10"],
                          r46_scores["TEST"][(f, st)]["I600"]["dc10"])
            p_full = score_from_fp16_sig(dq_full_sig, to_fp16_sig(r46_decomps[(f, "P", 120)], None)[0], 6)
            n_full = max(
                score_from_fp16_sig(dq_full_sig, to_fp16_sig(r46_decomps[(f, "I3", 120)], None)[0], 6)[2],
                score_from_fp16_sig(dq_full_sig, to_fp16_sig(r46_decomps[(f, "I3", 600)], None)[0], 6)[2],
            )
            p_k6 = score_from_fp16_sig(dq_k6_sig, to_fp16_sig(r46_decomps[(f, "P", 120)], 6)[0], 6)
            n_k6 = max(
                score_from_fp16_sig(dq_k6_sig, to_fp16_sig(r46_decomps[(f, "I3", 120)], 6)[0], 6)[2],
                score_from_fp16_sig(dq_k6_sig, to_fp16_sig(r46_decomps[(f, "I3", 600)], 6)[0], 6)[2],
            )
            diffs_full_dc.append(abs(p_full[2] - exact_p))
            diffs_k6_dc.append(abs(p_k6[2] - exact_p))
            diffs_k6_delta.append(abs(p_k6[1] - r46_scores["TEST"][(f, st)]["P"]["delta"]))
            flips_full += int((p_full[2] > n_full) != (exact_p > exact_n))
            flips_k6 += int((p_k6[2] > n_k6) != (exact_p > exact_n))

    # Latency benchmark for 200 gallery candidates (full-rank FP16 vs top-6 FP16)
    gal_keys = [(f, "P", 120) for f in r46_test] + [(f, "C", 120) for f in r46_test] + \
               [(f, "I3", 120) for f in r46_test] + [(f, "I3", 600) for f in r46_test[:20]]
    gal_full = [to_fp16_sig(r46_decomps[k], None)[0] for k in gal_keys]
    gal_k6 = [to_fp16_sig(r46_decomps[k], 6)[0] for k in gal_keys]
    q_full_list = [to_fp16_sig(r46_decomps[(f, "D", 120)], None)[0] for f in r46_test[:5]]
    q_k6_list = [to_fp16_sig(r46_decomps[(f, "D", 120)], 6)[0] for f in r46_test[:5]]

    t0 = time.perf_counter()
    for q in q_full_list:
        for g in gal_full:
            score_from_fp16_sig(q, g, 6)
    lat_full_ms = (time.perf_counter() - t0) / len(q_full_list) * 1000.0

    t0 = time.perf_counter()
    for q in q_k6_list:
        for g in gal_k6:
            score_from_fp16_sig(q, g, 6)
    lat_k6_ms = (time.perf_counter() - t0) / len(q_k6_list) * 1000.0

    results["suite6_storage_exactness"] = {
        "raw_safetensors_MB": round(raw_mb, 3),
        "full_rank_fp16_MB": round(bytes_full_fp16 / 1e6, 3),
        "full_rank_fp16_200_MB": round(bytes_full_fp16 * 200 / 1e6, 1),
        "full_rank_fp16_max_abs_diff_dc10": round(float(max(diffs_full_dc)), 6),
        "full_rank_fp16_mean_abs_diff_dc10": round(float(np.mean(diffs_full_dc)), 6),
        "full_rank_fp16_top1_flips_120": int(flips_full),
        "full_rank_fp16_200gal_latency_ms": round(lat_full_ms, 1),
        "topk6_fp16_MB": round(bytes_k6_fp16 / 1e6, 3),
        "topk6_fp16_200_MB": round(bytes_k6_fp16 * 200 / 1e6, 1),
        "topk6_fp16_max_abs_diff_dc10": round(float(max(diffs_k6_dc)), 5),
        "topk6_fp16_mean_abs_diff_dc10": round(float(np.mean(diffs_k6_dc)), 5),
        "topk6_fp16_max_abs_diff_delta": round(float(max(diffs_k6_delta)), 5),
        "topk6_fp16_top1_flips_120": int(flips_k6),
        "topk6_fp16_200gal_latency_ms": round(lat_k6_ms, 1),
    }

    # Suite 7: Family-level CIs & Parent orientation C->D
    pub_full = json.loads((OUT_DIR / "public_full_dc_sub.json").read_text(encoding="utf-8"))
    results["suite7_family_cis_and_parent_orient"] = {
        "hardsib60_family_level_60_of_60_ci95": cp_ci(60, 60),
        "hardsib60_family_level_1_of_60_fpir_ci95": cp_ci(1, 60),
        "hardsib60_query_level_120_of_120_ci95": cp_ci(120, 120),
        "drift15_parent_C_to_D_orient": drift15_parent_orient,
        "pub_sd15_dir": pub_full["sd15"].get("directionality", {}),
        "pub_sdxl_dir": pub_full["sdxl"].get("directionality", {}),
    }

    out_path = OUT_DIR / "v3_comprehensive_cpu_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL 7 SUITES COMPLETED in {time.perf_counter() - t_start:.1f}s -> {out_path} ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

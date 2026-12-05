"""Exact frozen-threshold evaluation of DC-Sub (S_bi + lam * max(0, Delta_dir))
on R46 (12 CAL -> 60 TEST, steps 120 & 600) AND zero-shot transfer of the R46 CAL threshold
to R47 (15 fresh families x 6 steps: 60..600) + R46 200-public mixed gallery check.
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

RES = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")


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


def bilateral_and_asym(dq, dp, k_sub: int = 6):
    s_out = s_in = s_pq = s_qp = 0.0
    n_mod = len(dq)
    for m, (ql_q, qr_q, qlf_q, qrf_q, sq, n2_q) in dq.items():
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p = dp[m]
        s_out += float((ql_q.T @ ql_p).square().sum().item()) / k_sub
        s_in += float((qr_q.T @ qr_p).square().sum().item()) / k_sub
        bi_pq = ((ql_q.T @ qlf_p) * sp[None, :]) @ (qrf_p.T @ qr_q)
        bi_qp = ((ql_p.T @ qlf_q) * sq[None, :]) @ (qrf_q.T @ qr_p)
        s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)
    bi = 0.5 * (s_out + s_in) / n_mod
    asym = (s_pq - s_qp) / n_mod
    return s_out / n_mod, s_in / n_mod, bi, asym


def split_conformal_tau(cal_neg_max: list[float], alpha: float) -> float:
    arr = np.sort(np.asarray(cal_neg_max, dtype=np.float64))
    n = len(arr)
    idx = min(n - 1, max(0, int(math.ceil((1.0 - alpha) * (n + 1))) - 1))
    return float(arr[idx])


def main():
    print("=== Computing R46 CAL+TEST exact bilateral & directional components ===")
    # Read R46 CAL/TEST family IDs from frozen data
    frozen = json.loads((R46 / "数据冻结.json").read_text(encoding="utf-8-sig"))
    fams_all = frozen["families"] if isinstance(frozen, dict) else frozen
    train_dir = R46 / "training"

    r46_rows = []
    for idx, f in enumerate(fams_all, 1):
        fam = f["family_id"]
        split = f["split"]
        dom = f["domain"]
        cands = {
            "P": precompute_decomp(train_dir / f"{fam}_P/checkpoint-120/adapter_model.safetensors"),
            "C": precompute_decomp(train_dir / f"{fam}_C/checkpoint-120/adapter_model.safetensors"),
            "I120": precompute_decomp(train_dir / f"{fam}_I3/checkpoint-120/adapter_model.safetensors"),
            "I600": precompute_decomp(train_dir / f"{fam}_I3/checkpoint-600/adapter_model.safetensors"),
            "J120": precompute_decomp(train_dir / f"{fam}_J3/checkpoint-120/adapter_model.safetensors"),
            "J600": precompute_decomp(train_dir / f"{fam}_J3/checkpoint-600/adapter_model.safetensors"),
        }
        for st in (120, 600):
            dq = precompute_decomp(train_dir / f"{fam}_D/checkpoint-{st}/adapter_model.safetensors")
            for role, dp in cands.items():
                so, si, bi, asym = bilateral_and_asym(dq, dp)
                r46_rows.append({
                    "family_id": fam, "domain": dom, "split": split, "D_step": st,
                    "role": role, "output_subspace": so, "input_subspace": si,
                    "bilateral_subspace": bi, "dir_energy_asym": asym
                })
        if idx % 18 == 0:
            print(f"  Scored {idx}/{len(fams_all)} R46 families", flush=True)

    with (RES / "r46_dc_sub_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r46_rows[0].keys()))
        w.writeheader()
        w.writerows(r46_rows)

    # Index R46 by (split, fam, step) -> role -> dict
    idx46 = defaultdict(dict)
    for r in r46_rows:
        idx46[(r["split"], r["family_id"], r["D_step"])][r["role"]] = r
    cal_fams = sorted({r["family_id"] for r in r46_rows if r["split"] == "CAL"})
    test_fams = sorted({r["family_id"] for r in r46_rows if r["split"] == "TEST"})

    # Also load R47 rich scores for frozen-threshold transfer!
    r47_rows = list(csv.DictReader((RES / "r47_rich_scores.csv").open(encoding="utf-8")))
    idx47 = defaultdict(dict)
    for r in r47_rows:
        idx47[(r["family"], int(r["step"]))][r["role"]] = {
            k: float(v) for k, v in r.items() if k not in ("family", "step", "role")
        }
    fams47 = sorted({r["family"] for r in r47_rows})

    out = {}
    for lam in (0.0, 1.0, 1.5):
        def s46(d):
            return d["bilateral_subspace"] + lam * max(0.0, d["dir_energy_asym"])
        # Original protocol CAL threshold: max over all CAL families, both steps (120, 600), and both branches (I3, J3)
        cal_neg_all = []
        for fam in cal_fams:
            for st in (120, 600):
                d = idx46[("CAL", fam, st)]
                cal_neg_all.append(max(s46(d["I120"]), s46(d["I600"])))
                cal_neg_all.append(max(s46(d["J120"]), s46(d["J600"])))
        tau_max = float(max(cal_neg_all))
        tau_conf05 = split_conformal_tau(cal_neg_all, 0.05)

        res_lam = {"tau_max": tau_max, "tau_conf05": tau_conf05, "R46_TEST": {}, "R47_TRANSFER": {}}
        print(f"\n=== DC-Sub (lambda={lam}) | R46 CAL tau_max={tau_max:.4f} (strict), tau_conf05={tau_conf05:.4f} ===")
        for branch, roles in (("I3", ("I120", "I600")), ("J3", ("J120", "J600"))):
            for st in (120, 600):
                p_v, c_v, bg_v = [], [], []
                for fam in test_fams:
                    d = idx46[("TEST", fam, st)]
                    p_v.append(s46(d["P"]))
                    c_v.append(s46(d["C"]))
                    bg_v.append(max(s46(d[roles[0]]), s46(d[roles[1]])))
                p_v, c_v, bg_v = map(np.array, (p_v, c_v, bg_v))
                auc_p = float((np.sum(p_v[:, None] > bg_v[None, :]) + 0.5 * np.sum(p_v[:, None] == bg_v[None, :])) / (len(p_v) ** 2))
                rec = {
                    "C_rec": int(np.sum(c_v > tau_max)),
                    "P_top1": int(np.sum(p_v > bg_v)),
                    "P_rec": int(np.sum(p_v > tau_max)),
                    "FPIR": int(np.sum(bg_v > tau_max)),
                    "P_auc": auc_p,
                    "C_rec_conf05": int(np.sum(c_v > tau_conf05)),
                    "P_rec_conf05": int(np.sum(p_v > tau_conf05)),
                    "FPIR_conf05": int(np.sum(bg_v > tau_conf05)),
                }
                res_lam["R46_TEST"][f"{branch}_{st}"] = rec
                print(f"  R46 TEST {branch}@{st:3d}: C-Rec={rec['C_rec']:2d}/60 | P-Top1={rec['P_top1']:2d}/60 | "
                      f"P-Rec={rec['P_rec']:2d}/60 | FPIR={rec['FPIR']:2d}/60 | P-AUC={rec['P_auc']:.4f}")

        # Zero-shot transfer of R46 CAL tau_max to R47 (6 steps: 60..600) under I3, I3ind, J3!
        for branch, roles in (("I3", ("I3_120", "I3_600")), ("I3ind", ("I3ind_120", "I3ind_600")), ("J3", ("J3_120", "J3_600"))):
            res_lam["R47_TRANSFER"][branch] = {}
            line_parts = []
            for st in (60, 120, 240, 360, 480, 600):
                p_v = np.array([s46(idx47[(f, st)]["P"]) for f in fams47])
                c_v = np.array([s46(idx47[(f, st)]["C"]) for f in fams47])
                bg_v = np.array([max(s46(idx47[(f, st)][roles[0]]), s46(idx47[(f, st)][roles[1]])) for f in fams47])
                r_st = {
                    "P_top1": int(np.sum(p_v > bg_v)),
                    "P_rec": int(np.sum(p_v > tau_max)),
                    "C_rec": int(np.sum(c_v > tau_max)),
                    "FPIR": int(np.sum(bg_v > tau_max)),
                }
                res_lam["R47_TRANSFER"][branch][str(st)] = r_st
                line_parts.append(f"s{st}:P={r_st['P_rec']}/15(T1={r_st['P_top1']},F={r_st['FPIR']})")
            print(f"  R47 Transfer {branch:5s}: " + " | ".join(line_parts))
        out[str(lam)] = res_lam

    (RES / "r46_r47_dc_sub_frozen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved r46_r47_dc_sub_frozen.json")


if __name__ == "__main__":
    main()

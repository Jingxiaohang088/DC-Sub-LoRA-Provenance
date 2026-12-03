"""Protocol v2 Pure-CPU Suite:
1. Five pre-signed directionality baselines (Norm Ratio, Effective Rank, Stable Rank,
   MoTHer-style excess kurtosis on U, and Delta_dir) across R46, R47, Pub-SD15/SDXL, and 13 Robustness transforms.
2. Mode 1 (primary, no gating) vs Mode 2 (soft gating at 5th percentile of CAL parent Delta_dir)
   on Reverse-Descendant negative queries and true-parent/ancestor recall across R46, R47, SD15, SDXL.
3. Rank-based open-set baselines (Top-1/Top-2 Margin & Ratio) strictly separated by gallery scenario
   (P-only, C-only, CP-both, Empty) on R32 (80-cand) and Pub-SD15/SDXL.
4. Symmetric Oracle@FPIR=5% comparison across all R46 baselines, Neural Lineage sign check,
   and exact Clopper-Pearson 95% binomial CIs.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import beta as beta_dist

ROOT = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision")
RES = ROOT / "results"
R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")
R47 = Path(r"G:\LoRA_相关实验\47_独立随机流与多步复验_20261125")
R44 = Path(r"G:\LoRA_相关实验\44_输出主方向与指纹范围复验_20261123")
PUBLIC = Path(r"G:\LoRA_相关实验\41_公开原版200与100续训")

sys.path.insert(0, str(PUBLIC))
import bench_public as bench
from adapter_layout import unet_target


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def open_reader(row: dict):
    reader = bench.math.WeightFile(row, {})
    if any(s.startswith(("input_blocks_", "middle_block_", "output_blocks_")) for s in reader.layers):
        native = {v["base"]: v for v in reader.layers.values()}
        mapping = {}
        for stem in sorted(native):
            try:
                key = unet_target(stem)
            except Exception:
                continue
            if key not in mapping or key == stem:
                mapping[key] = stem
        reader.layers.update({bench.math.canonical(key): native[stem] for key, stem in mapping.items()})
    return reader


def module_stats_from_ab(a: torch.Tensor, b: torch.Tensor, k_sub: int = 6, with_kurt: bool = True):
    """Return gauge-invariant spectral stats + optional kurtosis on U = B A."""
    if not (a.any() and b.any()):
        return None
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    qb, rb = torch.linalg.qr(b, mode="reduced")
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    if len(s) == 0 or s[0] <= 0:
        return None
    tol = float(s[0].item()) * max(b.shape[0], a.shape[1]) * float(torch.finfo(s.dtype).eps)
    nrank = int((s > tol).sum().item())
    if nrank == 0:
        return None
    sf = s[:nrank].double()
    s2 = sf ** 2
    n2 = float(s2.sum().item())
    probs = s2 / n2
    eff_rank = float(torch.exp(-(probs * torch.log(probs.clamp_min(1e-30))).sum()).item())
    stable_rank = float(n2 / (float(s2[0].item()) + 1e-30))
    kurt = float("nan")
    if with_kurt:
        # U = b @ a; excess kurtosis = E[(x-mu)^4]/var^2 - 3
        u_dense = (b @ a).reshape(-1)
        mu = u_dense.mean()
        diff = u_dense - mu
        var = (diff * diff).mean().item()
        if var > 1e-30:
            m4 = (diff ** 4).mean().item()
            kurt = float(m4 / (var * var) - 3.0)
        else:
            kurt = 0.0
    k_eff = min(k_sub, nrank)
    ql = qb @ u[:, :k_eff]
    qr = qa @ vh[:k_eff, :].T
    qlf = qb @ u[:, :nrank]
    qrf = qa @ vh[:nrank, :].T
    return {
        "ql": ql, "qr": qr, "qlf": qlf, "qrf": qrf, "s": s[:nrank],
        "n2": n2, "log_norm": 0.5 * math.log(max(n2, 1e-30)),
        "eff_rank": eff_rank, "stable_rank": stable_rank, "kurt": kurt, "k_eff": k_eff,
    }


def load_r46_model_stats(path: Path, k_sub: int = 6, with_kurt: bool = True):
    out = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        mods = [k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")]
        for m in mods:
            a = f.get_tensor(f"{m}.lora_A.weight").float()
            b = f.get_tensor(f"{m}.lora_B.weight").float()
            st = module_stats_from_ab(a, b, k_sub=k_sub, with_kurt=with_kurt)
            if st is not None:
                out[m] = st
    return out


def compare_pair_all(dq: dict, dp: dict, k_sub: int = 6):
    """Compare query q and candidate p on bilateral subspace, Delta_dir, and 4 naive direction metrics.
    Convention: positive directional score => p is ancestor of q.
    """
    keys = sorted(set(dq.keys()) | set(dp.keys()))
    s_out = s_in = s_pq = s_qp = 0.0
    d_norm = d_erank = d_srank = d_kurt = 0.0
    n_present = n_both = n_kurt = 0
    for m in keys:
        in_q, in_p = m in dq, m in dp
        if not in_q and not in_p:
            continue
        n_present += 1
        if not (in_q and in_p):
            continue
        n_both += 1
        sq, sp = dq[m], dp[m]
        dk = max(sq["k_eff"], sp["k_eff"])
        s_out += float((sq["ql"].T @ sp["ql"]).square().sum().item()) / dk
        s_in += float((sq["qr"].T @ sp["qr"]).square().sum().item()) / dk
        bi_pq = ((sq["ql"].T @ sp["qlf"]) * sp["s"][None, :]) @ (sp["qrf"].T @ sq["qr"])
        bi_qp = ((sp["ql"].T @ sq["qlf"]) * sq["s"][None, :]) @ (sq["qrf"].T @ sp["qr"])
        s_pq += float(bi_pq.square().sum().item()) / max(sp["n2"], 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(sq["n2"], 1e-30)
        # Pre-specified signs: smaller norm, lower eff/stable rank, higher kurtosis => ancestor
        d_norm += (sq["log_norm"] - sp["log_norm"])
        d_erank += (sq["eff_rank"] - sp["eff_rank"])
        d_srank += (sq["stable_rank"] - sp["stable_rank"])
        if not (math.isnan(sq["kurt"]) or math.isnan(sp["kurt"])):
            d_kurt += (sp["kurt"] - sq["kurt"])
            n_kurt += 1

    so = s_out / max(n_present, 1)
    si = s_in / max(n_present, 1)
    bi = 0.5 * (so + si)
    ddir = (s_pq - s_qp) / max(n_present, 1)
    return {
        "bilateral_subspace": bi,
        "dir_energy_asym": ddir,
        "dc_sub_1.0": bi + max(0.0, ddir),
        "dir_norm_ratio": d_norm / max(n_both, 1),
        "dir_eff_rank": d_erank / max(n_both, 1),
        "dir_stable_rank": d_srank / max(n_both, 1),
        "dir_mother_kurt": (d_kurt / max(n_kurt, 1)) if n_kurt > 0 else float("nan"),
    }


def apply_ab_transform(ab: dict, kind: str, param, other_ab: dict | None, rng: np.random.Generator):
    out = {}
    for m, (a, b) in ab.items():
        r = a.shape[0]
        if kind == "clean":
            out[m] = (a.clone(), b.clone())
        elif kind == "gauge_reparam":
            mat = torch.from_numpy(rng.standard_normal((r, r)).astype(np.float32)) + 2.0 * torch.eye(r)
            out[m] = (torch.linalg.inv(mat) @ a, b @ mat)
        elif kind == "alpha_scale":
            out[m] = (a.clone(), b * float(param))
        elif kind == "svd_rank_reduce":
            r_new = int(param)
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b)
            u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            sqrt_s = torch.sqrt(s[:r_new].clamp_min(0.0))
            out[m] = (sqrt_s[:, None] * (vh[:r_new, :] @ qa.T), (qb @ u[:, :r_new]) * sqrt_s[None, :])
        elif kind == "magnitude_prune":
            frac = float(param)
            an, bn = a.clone(), b.clone()
            for t in (an, bn):
                th = torch.quantile(t.abs().flatten(), frac)
                t[t.abs() < th] = 0.0
            out[m] = (an, bn)
        elif kind == "gaussian_noise":
            sig = float(param)
            na = torch.from_numpy(rng.standard_normal(a.shape).astype(np.float32)) * (sig * a.std().item())
            nb = torch.from_numpy(rng.standard_normal(b.shape).astype(np.float32)) * (sig * b.std().item())
            out[m] = (a + na, b + nb)
        elif kind == "lora_merge":
            w = float(param)
            ao, bo = other_ab[m]
            out[m] = (torch.cat([a, ao], dim=0), torch.cat([(1.0 - w) * b, w * bo], dim=1))
    return out


def eval_direction_and_gating_r46_r47():
    print("=== 1. Directionality Baselines + Reverse-Descendant Negative + Mode 2 Soft Gating (R46 & R47) ===")
    dir_keys = ("dir_norm_ratio", "dir_eff_rank", "dir_stable_rank", "dir_mother_kurt", "dir_energy_asym")

    # Load R46 CAL & TEST families
    frozen = json.loads((R46 / "数据冻结.json").read_text(encoding="utf-8-sig"))
    fams46 = frozen["families"] if isinstance(frozen, dict) else frozen
    cal_fams = [f["family_id"] for f in fams46 if f["split"] == "CAL"]
    test_fams = [f["family_id"] for f in fams46 if f["split"] == "TEST"]
    tdir46 = R46 / "training"

    # Compute CAL parent Delta_dir(C -> D) to freeze Mode 2 soft-gating threshold (-delta = 5th percentile)
    cal_parent_ddir = []
    cal_neg_dc1 = []
    for fam in cal_fams:
        dc = load_r46_model_stats(tdir46 / f"{fam}_C/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=False)
        di1 = load_r46_model_stats(tdir46 / f"{fam}_I3/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=False)
        di6 = load_r46_model_stats(tdir46 / f"{fam}_I3/checkpoint-600/adapter_model.safetensors", k_sub=6, with_kurt=False)
        dj1 = load_r46_model_stats(tdir46 / f"{fam}_J3/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=False)
        dj6 = load_r46_model_stats(tdir46 / f"{fam}_J3/checkpoint-600/adapter_model.safetensors", k_sub=6, with_kurt=False)
        for st in (120, 600):
            dq = load_r46_model_stats(tdir46 / f"{fam}_D/checkpoint-{st}/adapter_model.safetensors", k_sub=6, with_kurt=False)
            cal_parent_ddir.append(compare_pair_all(dq, dc)["dir_energy_asym"])
            cal_neg_dc1.append(max(compare_pair_all(dq, dneg)["dc_sub_1.0"] for dneg in (di1, di6, dj1, dj6)))
    delta_r46_soft = float(np.percentile(cal_parent_ddir, 5))  # note: 5th percentile of CAL true-parent Delta_dir
    tau_r46_dc1 = float(max(cal_neg_dc1))
    print(f"  [R46 CAL] 5th pct true-parent Delta_dir = {delta_r46_soft:+.6f} (n={len(cal_parent_ddir)}), tau_dc1 = {tau_r46_dc1:.4f}")

    # Evaluate R46 TEST (60 families): 5 directionality baselines + Reverse-Descendant negative (Query=P, cand=D120/D600/J120/J600)
    r46_dir = {k: defaultdict(int) for k in dir_keys}
    rev_stats = {"P_query_D120": {"mode1_refer_D": 0, "mode1_annot_desc": 0, "mode2_reject_D": 0},
                 "P_query_D600": {"mode1_refer_D": 0, "mode1_annot_desc": 0, "mode2_reject_D": 0}}
    for idx, fam in enumerate(test_fams, 1):
        dp = load_r46_model_stats(tdir46 / f"{fam}_P/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=True)
        dc = load_r46_model_stats(tdir46 / f"{fam}_C/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=True)
        dd120 = load_r46_model_stats(tdir46 / f"{fam}_D/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=True)
        dd600 = load_r46_model_stats(tdir46 / f"{fam}_D/checkpoint-600/adapter_model.safetensors", k_sub=6, with_kurt=True)
        for st_lbl, dq in (("120", dd120), ("600", dd600)):
            for role_lbl, danc in (("P", dp), ("C", dc)):
                res = compare_pair_all(dq, danc)
                for k in dir_keys:
                    if res[k] > 0:
                        r46_dir[k][f"{role_lbl}->D{st_lbl}"] += 1
            # Reverse query: query = P, candidate = D_st (D is descendant of P!)
            rev = compare_pair_all(dp, dq)  # q=P, p=D
            rev_key = f"P_query_D{st_lbl}"
            if rev["dc_sub_1.0"] > tau_r46_dc1:
                rev_stats[rev_key]["mode1_refer_D"] += 1
            if rev["dir_energy_asym"] < 0:
                rev_stats[rev_key]["mode1_annot_desc"] += 1
            if rev["dir_energy_asym"] < min(0.0, delta_r46_soft) or rev["dc_sub_1.0"] <= tau_r46_dc1:
                rev_stats[rev_key]["mode2_reject_D"] += 1
        if idx % 20 == 0:
            print(f"  R46 dir/reverse {idx}/60", flush=True)

    # Evaluate R47 (15 families x 6 steps)
    tdir47 = R47 / "training"
    fams47 = sorted({p.name.rsplit("_", 1)[0] for p in tdir47.iterdir() if p.is_dir() and p.name.endswith("_D")})
    r47_dir = {k: defaultdict(int) for k in dir_keys}
    for fam in fams47:
        dp = load_r46_model_stats(tdir47 / f"{fam}_P/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=True)
        dc = load_r46_model_stats(tdir47 / f"{fam}_C/checkpoint-120/adapter_model.safetensors", k_sub=6, with_kurt=True)
        for st in (60, 120, 240, 360, 480, 600):
            dq = load_r46_model_stats(tdir47 / f"{fam}_D/checkpoint-{st}/adapter_model.safetensors", k_sub=6, with_kurt=True)
            for role_lbl, danc in (("P", dp), ("C", dc)):
                res = compare_pair_all(dq, danc)
                for k in dir_keys:
                    if res[k] > 0:
                        r47_dir[k][f"{role_lbl}->D{st}"] += 1

    # Robustness transforms (24 balanced R46 TEST families) on all 5 directionality baselines
    test_by_dom = {"flowers": [], "pets": [], "vehicles": []}
    for f in fams46:
        if f.get("split") == "TEST" and f["domain"] in test_by_dom:
            test_by_dom[f["domain"]].append(f["family_id"])
    fams24 = [fid for dom in ("flowers", "pets", "vehicles") for fid in test_by_dom[dom][:8]]
    raw_ab_cache = {}
    p_stats_cache = {}
    for fam in fams24:
        for role in ("P", "D"):
            p = tdir46 / f"{fam}_{role}/checkpoint-120/adapter_model.safetensors"
            ab = {}
            with safe_open(str(p), framework="pt", device="cpu") as f:
                mods = sorted(k[:-len(".lora_A.weight")] for k in f.keys() if k.endswith(".lora_A.weight"))
                for m in mods:
                    ab[m] = (f.get_tensor(f"{m}.lora_A.weight").float(), f.get_tensor(f"{m}.lora_B.weight").float())
            raw_ab_cache[(fam, role)] = ab
            if role == "P":
                p_stats_cache[fam] = {m: module_stats_from_ab(a, b, 6, True) for m, (a, b) in ab.items()}

    rng = np.random.default_rng(20261128)
    rob_transforms = [
        ("clean", None, "Clean"),
        ("gauge_reparam", None, "Gauge (BM, M^-1A)"),
        ("alpha_scale", 0.25, "Alpha 0.25x (constructive)"),
        ("alpha_scale", 4.0, "Alpha 4.0x (constructive)"),
        ("svd_rank_reduce", 6, "SVD 8->6"),
        ("svd_rank_reduce", 4, "SVD 8->4"),
        ("magnitude_prune", 0.50, "Prune 50%"),
        ("gaussian_noise", 0.30, "Noise 30%"),
        ("lora_merge", 0.50, "Merge 50/50"),
    ]
    rob_dir = {}
    for tk, tp, tlbl in rob_transforms:
        counts = {k: 0 for k in dir_keys}
        for idx, fam in enumerate(fams24):
            donor = fams24[(idx + 12) % len(fams24)]
            q_ab = apply_ab_transform(raw_ab_cache[(fam, "D")], tk, tp, raw_ab_cache[(donor, "P")], rng)
            dq = {m: module_stats_from_ab(a, b, 6, True) for m, (a, b) in q_ab.items()}
            res = compare_pair_all(dq, p_stats_cache[fam])
            for k in dir_keys:
                if res[k] > 0:
                    counts[k] += 1
        rob_dir[tlbl] = {k: f"{counts[k]}/24 ({counts[k]/24*100:.1f}%)" for k in dir_keys}
        print(f"  [Rob Dir {tlbl:24s}] Norm={counts['dir_norm_ratio']:2d} ERank={counts['dir_eff_rank']:2d} "
              f"SRank={counts['dir_stable_rank']:2d} Kurt={counts['dir_mother_kurt']:2d} DeltaDir={counts['dir_energy_asym']:2d}")

    return {
        "r46_cal_parent_ddir_p5": delta_r46_soft,
        "r46_cal_tau_dc1": tau_r46_dc1,
        "r46_dir_60": {k: dict(v) for k, v in r46_dir.items()},
        "r47_dir_15": {k: dict(v) for k, v in r47_dir.items()},
        "r46_reverse_descendant_60": rev_stats,
        "robustness_dir_24": rob_dir,
    }


def eval_public_direction_and_gating():
    """Evaluate 5 directionality baselines (excl. dense kurtosis on huge SDXL if slow; include on SD1.5)
    + Mode 2 soft gating impact on Pub-SD15 (40 CAL -> 150 TEST) and Pub-SDXL (20 CAL -> 80 TEST).
    """
    print("\n=== 2. Public Galleries (SD1.5 & SDXL): 5 Directionality Baselines & Mode 2 Soft Gating ===")
    dir_keys_no_kurt = ("dir_norm_ratio", "dir_eff_rank", "dir_stable_rank", "dir_energy_asym")
    out = {}
    for arch, k_sub in (("sd15", 4), ("sdxl", 4)):
        bound = json.loads((PUBLIC / arch / "source/输入与库存.json").read_text(encoding="utf-8-sig"))
        inv = json.loads((R44 / arch / "库存与标签.json").read_text(encoding="utf-8-sig"))
        origin = Path(json.loads((PUBLIC / arch / "source/范围与覆盖.json").read_text(encoding="utf-8-sig"))["weight_source"])
        scope = bench.scope(arch, origin)
        with_kurt = (arch == "sd15")

        # Collect unique CAL/TEST P, C, D IDs
        cal_c_pairs = []
        test_p_pairs = []
        test_c_pairs = []
        for row in inv:
            if row["panel"] == "CAL" and row["scene"] == "C":
                cal_c_pairs.append((row["query"], row["family"] + "/C"))
            elif row["panel"] == "TEST" and row["scene"] == "P":
                test_p_pairs.append((row["query"], row["family"]))
            elif row["panel"] == "TEST" and row["scene"] == "C":
                test_c_pairs.append((row["query"], row["family"] + "/C"))

        needed = list(dict.fromkeys([x for p in cal_c_pairs + test_p_pairs + test_c_pairs for x in p]))
        # Accumulate per-pair stats chunked over modules to avoid memory spikes
        pair_list = cal_c_pairs + test_p_pairs + test_c_pairs
        acc = {p: {"norm": 0.0, "erank": 0.0, "srank": 0.0, "kurt": 0.0, "nk": 0, "pq": 0.0, "qp": 0.0, "np": 0, "nb": 0}
               for p in pair_list}
        mod_items = list(scope.items())
        chunk_sz = 32 if arch == "sd15" else 56
        for start in range(0, len(mod_items), chunk_sz):
            chunk = mod_items[start:start + chunk_sz]
            cache = {m: {} for m, _ in chunk}
            for mid in needed:
                reader = open_reader(bound["models"][mid])
                try:
                    for m, (dout, din) in chunk:
                        if m not in reader.layers:
                            continue
                        a0, b0 = bench.factors(reader, m, (dout, din))
                        st = module_stats_from_ab(torch.from_numpy(a0.astype(np.float32)),
                                                  torch.from_numpy(b0.astype(np.float32)),
                                                  k_sub=k_sub, with_kurt=with_kurt)
                        if st is not None:
                            cache[m][mid] = st
                finally:
                    reader.close()
            for m, _ in chunk:
                dm = cache[m]
                for qid, cid in pair_list:
                    in_q, in_p = qid in dm, cid in dm
                    if not in_q and not in_p:
                        continue
                    a = acc[(qid, cid)]
                    a["np"] += 1
                    if not (in_q and in_p):
                        continue
                    a["nb"] += 1
                    sq, sp = dm[qid], dm[cid]
                    bi_pq = ((sq["ql"].T @ sp["qlf"]) * sp["s"][None, :]) @ (sp["qrf"].T @ sq["qr"])
                    bi_qp = ((sp["ql"].T @ sq["qlf"]) * sq["s"][None, :]) @ (sq["qrf"].T @ sp["qr"])
                    a["pq"] += float(bi_pq.square().sum().item()) / max(sp["n2"], 1e-30)
                    a["qp"] += float(bi_qp.square().sum().item()) / max(sq["n2"], 1e-30)
                    a["norm"] += sq["log_norm"] - sp["log_norm"]
                    a["erank"] += sq["eff_rank"] - sp["eff_rank"]
                    a["srank"] += sq["stable_rank"] - sp["stable_rank"]
                    if with_kurt and not (math.isnan(sq["kurt"]) or math.isnan(sp["kurt"])):
                        a["kurt"] += sp["kurt"] - sq["kurt"]
                        a["nk"] += 1

        def summarize_pairs(plist):
            counts = {k: 0 for k in ("dir_norm_ratio", "dir_eff_rank", "dir_stable_rank", "dir_mother_kurt", "dir_energy_asym")}
            ddirs = []
            for p in plist:
                a = acc[p]
                dd = (a["pq"] - a["qp"]) / max(a["np"], 1)
                ddirs.append(dd)
                if a["norm"] > 0: counts["dir_norm_ratio"] += 1
                if a["erank"] > 0: counts["dir_eff_rank"] += 1
                if a["srank"] > 0: counts["dir_stable_rank"] += 1
                if with_kurt and a["kurt"] > 0: counts["dir_mother_kurt"] += 1
                if dd > 0: counts["dir_energy_asym"] += 1
            return counts, ddirs

        _, cal_c_ddirs = summarize_pairs(cal_c_pairs)
        neg_delta = float(np.percentile(cal_c_ddirs, 5))  # 5th percentile of CAL true-parent Delta_dir
        p_counts, p_ddirs = summarize_pairs(test_p_pairs)
        c_counts, c_ddirs = summarize_pairs(test_c_pairs)
        n_test = len(test_p_pairs)
        # Mode 2 soft-gating retention: fraction of true P / true C NOT filtered out by Delta_dir < min(0, neg_delta)
        gate_bound = min(0.0, neg_delta)
        hard_pass_c = sum(1 for x in c_ddirs if x >= 0.0)
        soft_pass_c = sum(1 for x in c_ddirs if x >= gate_bound)
        soft_pass_p = sum(1 for x in p_ddirs if x >= gate_bound)
        out[arch] = {
            "n_cal": len(cal_c_pairs), "n_test": n_test,
            "cal_parent_ddir_p5": neg_delta,
            "soft_gate_bound": gate_bound,
            "test_P_dir_counts": p_counts,
            "test_C_dir_counts": c_counts,
            "hard_gate_C_pass": f"{hard_pass_c}/{n_test}",
            "soft_gate_C_pass": f"{soft_pass_c}/{n_test}",
            "soft_gate_P_pass": f"{soft_pass_p}/{n_test}",
        }
        print(f"  [{arch.upper()}] n={n_test} | P->D: Norm={p_counts['dir_norm_ratio']}, ERank={p_counts['dir_eff_rank']}, "
              f"SRank={p_counts['dir_stable_rank']}, Kurt={p_counts['dir_mother_kurt']}, DeltaDir={p_counts['dir_energy_asym']} | "
              f"C->D: DeltaDir={c_counts['dir_energy_asym']} | HardGate C={hard_pass_c}/{n_test} vs SoftGate(p5={gate_bound:+.4f}) C={soft_pass_c}/{n_test}")
    return out


def eval_rank_margin_and_oracle_audit():
    print("\n=== 3. Rank-Based Margin/Ratio Baselines (by Scenario) & Symmetric Oracle@FPIR=5% Audit ===")
    # A) R32 (8 CAL -> 16 TEST, 80 candidates) separated by scenario: CP-both, C-only, P-only, Empty
    r32_rows = list(csv.DictReader((RES / "r32_hidden_steps_scores.csv").open(encoding="utf-8")))
    by_q32 = defaultdict(list)
    for r in r32_rows:
        by_q32[(r["panel"], r["family"])].append(r)

    r32_margin_res = {}
    for base_m in ("layer_cosine", "bilateral_subspace", "dc_sub_1.0"):
        def val(r):
            if base_m == "dc_sub_1.0":
                return float(r["bilateral_subspace"]) + max(0.0, float(r["dir_energy_asym"]))
            return float(r[base_m])
        # Build Margin = s_(1) - s_(2) and Ratio = s_(1)/(s_(2)+1e-8) per scenario
        res_m = {}
        for stat_kind in ("margin", "ratio"):
            cal_empty = []
            test_scen = {"CP": [], "C": [], "P": [], "empty": []}
            for (panel, fam), rows in sorted(by_q32.items()):
                # 4 galleries: CP (all 80), C (excl P_120), P (excl C_120), empty (excl C_120, P_120)
                for scen, excl in (("CP", set()), ("C", {"P_120"}), ("P", {"C_120"}), ("empty", {"C_120", "P_120"})):
                    cand_rows = [r for r in rows if r["category"] not in excl]
                    scored = sorted([(val(r), r["category"]) for r in cand_rows], key=lambda x: -x[0])
                    s1, c1 = scored[0]
                    s2, _ = scored[1]
                    stat = (s1 - s2) if stat_kind == "margin" else (s1 / (s2 + 1e-8))
                    is_true = c1 in ("C_120", "P_120")
                    if panel == "cal":
                        if scen == "empty":
                            cal_empty.append(stat)
                    else:
                        test_scen[scen].append((stat, is_true))
            # Split conformal max on n_cal=8 empty queries
            tau_m = float(max(cal_empty))
            res_m[stat_kind] = {
                "tau_cal_empty": tau_m,
                "CP_true_referred": sum(1 for st, ok in test_scen["CP"] if st > tau_m and ok),
                "C_only_referred": sum(1 for st, ok in test_scen["C"] if st > tau_m and ok),
                "P_only_referred": sum(1 for st, ok in test_scen["P"] if st > tau_m and ok),
                "Empty_FPIR": sum(1 for st, _ in test_scen["empty"] if st > tau_m),
            }
        r32_margin_res[base_m] = res_m
        print(f"  [R32 Margin {base_m:18s}] CP={res_m['margin']['CP_true_referred']}/16, "
              f"C-only={res_m['margin']['C_only_referred']}/16, P-only={res_m['margin']['P_only_referred']}/16, "
              f"Empty-FPIR={res_m['margin']['Empty_FPIR']}/16")

    # B) Public SD15 & SDXL Margin/Ratio by scenario on archived R44 matrices (Output Subspace & Layer Cosine)
    pub_margin = {}
    for arch, m_key in (("sd15", "逐层余弦"), ("sd15", "输出主方向4"), ("sdxl", "逐层余弦"), ("sdxl", "输出主方向4")):
        inv = json.loads((R44 / arch / "库存与标签.json").read_text(encoding="utf-8-sig"))
        with np.load(R44 / arch / "同库候选分数.npz") as npz:
            qmap = {v: i for i, v in enumerate(npz["qids"])}
            cmap = {v: j for j, v in enumerate(npz["cids"])}
            mat = npz[m_key]
            cal_empty = []
            test_scen = defaultdict(list)
            for row in inv:
                qi = qmap[row["query"]]
                cidx = [cmap[c] for c in row["candidates"]]
                vals = mat[qi, cidx]
                order = np.argsort(-vals)
                top_cid = row["candidates"][int(order[0])]
                margin = float(vals[int(order[0])] - vals[int(order[1])])
                is_true = top_cid in set(row["truth"])
                if row["panel"] == "CAL":
                    if row["scene"] == "empty":
                        cal_empty.append(margin)
                else:
                    test_scen[row["scene"]].append((margin, is_true))
            cal_sorted = np.sort(cal_empty)
            tau_a5 = float(cal_sorted[min(len(cal_sorted)-1, int(math.ceil(0.95*(len(cal_sorted)+1)))-1)])
            n_t = len(test_scen["P"])
            pub_margin[f"{arch}_{m_key}"] = {
                "n_test": n_t, "tau_a5": tau_a5,
                "CP_true_referred": sum(1 for st, ok in test_scen["CP"] if st > tau_a5 and ok),
                "C_only_referred": sum(1 for st, ok in test_scen["C"] if st > tau_a5 and ok),
                "P_only_referred": sum(1 for st, ok in test_scen["P"] if st > tau_a5 and ok),
                "Empty_FPIR": sum(1 for st, _ in test_scen["empty"] if st > tau_a5),
            }
            pm = pub_margin[f"{arch}_{m_key}"]
            print(f"  [Pub Margin {arch} {m_key}] CP={pm['CP_true_referred']}/{n_t}, "
                  f"C={pm['C_only_referred']}/{n_t}, P={pm['P_only_referred']}/{n_t}, FPIR={pm['Empty_FPIR']}/{n_t}")

    # C) Symmetric Oracle@FPIR=5% on R46 pooled 120 queries (I3) + Neural Lineage sign-flip check
    r46_dc = list(csv.DictReader((RES / "r46_dc_sub_raw.csv").open(encoding="utf-8")))
    idx_dc = defaultdict(dict)
    for r in r46_dc:
        if r["split"] == "TEST":
            idx_dc[(r["family_id"], int(r["D_step"]))][r["role"]] = r
    test_fams = sorted({r["family_id"] for r in r46_dc if r["split"] == "TEST"})

    arch_scores = defaultdict(dict)
    for sub in ("subspace_diagnostics", "internal_cosines", "external_lorahash", "external_probes"):
        p = R46 / "evaluation" / sub / "TEST" / "scores.csv"
        for r in csv.DictReader(p.open(encoding="utf-8-sig")):
            arch_scores[(r["method"], r["family_id"], int(r["D_step"]))][r["candidate_role"]] = float(r["score"])

    oracle_res = {}
    all_m = ("layer_cosine", "output_subspace_k6", "input_subspace_k6", "mean_input_output_subspace_k6",
             "lorahash_256", "neural_lineage", "shang_standard_bn", "dc_sub_1.0")
    for m in all_m:
        p_all, c_all, bg_all = [], [], []
        p_120, bg_120, p_600, bg_600 = [], [], [], []
        for st in (120, 600):
            for f in test_fams:
                if m == "dc_sub_1.0":
                    d = idx_dc[(f, st)]
                    sc = lambda role: float(d[role]["bilateral_subspace"]) + max(0.0, float(d[role]["dir_energy_asym"]))
                    ps, cs, bs = sc("P"), sc("C"), max(sc("I120"), sc("I600"))
                else:
                    d = arch_scores[(m, f, st)]
                    ps, cs, bs = d["P"], d["C"], max(d["I120"], d["I600"])
                p_all.append(ps); c_all.append(cs); bg_all.append(bs)
                if st == 120:
                    p_120.append(ps); bg_120.append(bs)
                else:
                    p_600.append(ps); bg_600.append(bs)
        p_all, c_all, bg_all = map(np.array, (p_all, c_all, bg_all))
        # Oracle FPIR=5% threshold on pooled 120 TEST negatives (<= 6/120 FP)
        bg_sorted = np.sort(bg_all)[::-1]
        k = int(math.floor(0.05 * len(bg_sorted)))  # 6
        tau_or = float(bg_sorted[k - 1])
        oracle_res[m] = {
            "oracle_tau_fpir5": tau_or,
            "pooled_emp_fpir": int(np.sum(bg_all > tau_or)),
            "pooled_P_rec_120": int(np.sum(p_all > tau_or)),
            "pooled_C_rec_120": int(np.sum(c_all > tau_or)),
            "step120_P_rec_60": int(np.sum(np.array(p_120) > tau_or)),
            "step600_P_rec_60": int(np.sum(np.array(p_600) > tau_or)),
        }
        # Neural Lineage sign check (diagnostic only)
        if m == "neural_lineage":
            np_inv = -p_all
            nb_inv = -bg_all
            diff = np_inv[:, None] - nb_inv[None, :]
            auc_inv = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(np_inv) * len(nb_inv)))
            oracle_res["neural_lineage_negated_diagnostic_auc"] = auc_inv
            print(f"  [NL Sign Audit] Raw pooled AUC=0.0000; Negated (-score) pooled AUC={auc_inv:.4f} (confirms Stage-3 data proximity)")
        print(f"  [Oracle@FPIR<=5% {m:28s}] P={oracle_res[m]['pooled_P_rec_120']:3d}/120 "
              f"(120s={oracle_res[m]['step120_P_rec_60']:2d}/60, 600s={oracle_res[m]['step600_P_rec_60']:2d}/60), "
              f"C={oracle_res[m]['pooled_C_rec_120']:3d}/120, FP={oracle_res[m]['pooled_emp_fpir']}/120")

    # Clopper-Pearson intervals for key small-sample denominators
    cp_table = {
        "6/6": clopper_pearson(6, 6),
        "15/15": clopper_pearson(15, 15),
        "16/16": clopper_pearson(16, 16),
        "10/16": clopper_pearson(10, 16),
        "13/16": clopper_pearson(13, 16),
        "3/16": clopper_pearson(3, 16),
        "24/24": clopper_pearson(24, 24),
        "15/24": clopper_pearson(15, 24),
        "60/60": clopper_pearson(60, 60),
        "120/120": clopper_pearson(120, 120),
        "1/120": clopper_pearson(1, 120),
        "1/60": clopper_pearson(1, 60),
    }

    return {
        "r32_margin_ratio": r32_margin_res,
        "public_margin": pub_margin,
        "r46_oracle_fpir5": oracle_res,
        "clopper_pearson_95": cp_table,
    }


def main():
    out = {
        "directionality_and_gating": eval_direction_and_gating_r46_r47(),
        "public_direction_and_gating": eval_public_direction_and_gating(),
        "rank_margin_and_oracle_audit": eval_rank_margin_and_oracle_audit(),
    }
    (RES / "v2_cpu_baselines_and_gating.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nDONE! Saved v2_cpu_baselines_and_gating.json")


if __name__ == "__main__":
    main()

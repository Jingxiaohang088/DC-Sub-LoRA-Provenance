"""Full Public Gallery DC-Sub Evaluation on ALL SD 1.5 (40 CAL / 150 TEST, 200-cand)
and ALL SDXL (20 CAL / 80 TEST, 100-cand) chains from R41/R44 frozen inventories.

Uses chunked module loading (low peak RAM) with exact R44 module scope, alpha scaling,
numerical rank, k_sub=4, and exact four-scene evaluation (CP, C, P, empty).
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

PUBLIC = Path(r"G:\LoRA_相关实验\41_公开原版200与100续训")
R44 = Path(r"G:\LoRA_相关实验\44_输出主方向与指纹范围复验_20261123")
RES = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
sys.path.insert(0, str(PUBLIC))

import numpy as np
import torch
import bench_public as bench
from adapter_layout import unet_target


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig"))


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


def decomp_module(a0: np.ndarray, b0: np.ndarray, dout: int, din: int, k_sub: int = 4):
    if not (a0.any() and b0.any()):
        return None
    a = torch.from_numpy(a0.astype(np.float32))
    b = torch.from_numpy(b0.astype(np.float32))
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    qb, rb = torch.linalg.qr(b, mode="reduced")
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    if len(s) == 0 or s[0] <= 0:
        return None
    tol = float(s[0].item()) * max(dout, din) * float(torch.finfo(s.dtype).eps)
    nrank = int((s > tol).sum().item())
    if nrank == 0:
        return None
    k_eff = min(k_sub, nrank)
    ql = (qb @ u[:, :k_eff]).numpy()
    qr = (qa @ vh[:k_eff, :].T).numpy()
    qlf = (qb @ u[:, :nrank]).numpy()
    qrf = (qa @ vh[:nrank, :].T).numpy()
    sf = s[:nrank].numpy()
    n2 = float((s[:nrank].double() ** 2).sum().item())
    return (ql, qr, qlf, qrf, sf, n2, k_eff)


def eval_open_set(pos: np.ndarray, neg_max: np.ndarray, n_boot: int = 2000):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg_max, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    auc = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))
    top1 = float(np.mean(pos > neg))
    all_vals = np.unique(np.concatenate([pos, neg]))
    th = np.concatenate([[all_vals.max() + 1e-9], all_vals[::-1], [all_vals.min() - 1e-9]])
    fpir = np.array([np.mean(neg > t) for t in th])
    fnir = np.array([np.mean(pos <= t) for t in th])
    res = {"n": len(pos), "auc": auc, "top1": top1}
    for alpha in (0.01, 0.05):
        valid = np.where(fpir <= alpha + 1e-12)[0]
        idx = valid[np.argmin(fnir[valid])]
        res[f"fnir@fpir{int(alpha*100)}"] = float(fnir[idx])
        res[f"emp_fpir@{int(alpha*100)}"] = float(fpir[idx])
    rng = np.random.default_rng(20261126)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(pos), size=len(pos))
        d_b = pos[idx][:, None] - neg[idx][None, :]
        aucs.append(float((np.sum(d_b > 0) + 0.5 * np.sum(d_b == 0)) / (len(pos) ** 2)))
    res["auc_ci95"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    return res


def compute_matrices_chunked(bound: dict, qids: list[str], cids: list[str], scope: dict,
                             k_sub: int = 4, chunk_size: int = 24):
    nq, nc = len(qids), len(cids)
    all_ids = list(dict.fromkeys(qids + cids))
    sum_out = np.zeros((nq, nc), dtype=np.float64)
    sum_in = np.zeros((nq, nc), dtype=np.float64)
    sum_pq = np.zeros((nq, nc), dtype=np.float64)
    sum_qp = np.zeros((nq, nc), dtype=np.float64)
    present = np.zeros((nq, nc), dtype=np.int32)
    both = np.zeros((nq, nc), dtype=np.int32)

    mod_items = list(scope.items())
    t0 = time.perf_counter()
    for start in range(0, len(mod_items), chunk_size):
        chunk = mod_items[start:start + chunk_size]
        chunk_decomps = {m: {} for m, _ in chunk}
        for mid in all_ids:
            reader = open_reader(bound["models"][mid])
            try:
                for m, (dout, din) in chunk:
                    if m not in reader.layers:
                        continue
                    a0, b0 = bench.factors(reader, m, (dout, din))
                    d = decomp_module(a0, b0, dout, din, k_sub=k_sub)
                    if d is not None:
                        chunk_decomps[m][mid] = d
            finally:
                reader.close()

        for m, (dout, din) in chunk:
            dmap = chunk_decomps[m]
            q_act = [(i, dmap[qid]) for i, qid in enumerate(qids) if qid in dmap]
            c_act = [(j, dmap[cid]) for j, cid in enumerate(cids) if cid in dmap]
            if not q_act and not c_act:
                continue

            q_mask = np.zeros(nq, dtype=bool)
            c_mask = np.zeros(nc, dtype=bool)
            if q_act:
                q_mask[[i for i, _ in q_act]] = True
            if c_act:
                c_mask[[j for j, _ in c_act]] = True
            present += (q_mask[:, None] | c_mask[None, :])
            if not (q_act and c_act):
                continue

            q_idx = np.array([i for i, _ in q_act], dtype=np.int64)
            c_idx = np.array([j for j, _ in c_act], dtype=np.int64)
            both[np.ix_(q_idx, c_idx)] += 1

            ql_q = np.zeros((len(q_act), dout, k_sub), dtype=np.float32)
            qr_q = np.zeros((len(q_act), din, k_sub), dtype=np.float32)
            kq_arr = np.zeros(len(q_act), dtype=np.int32)
            for ii, (_, tup) in enumerate(q_act):
                k_eff = tup[6]
                ql_q[ii, :, :k_eff] = tup[0]
                qr_q[ii, :, :k_eff] = tup[1]
                kq_arr[ii] = k_eff

            ql_c = np.zeros((len(c_act), dout, k_sub), dtype=np.float32)
            qr_c = np.zeros((len(c_act), din, k_sub), dtype=np.float32)
            kc_arr = np.zeros(len(c_act), dtype=np.int32)
            for jj, (_, tup) in enumerate(c_act):
                k_eff = tup[6]
                ql_c[jj, :, :k_eff] = tup[0]
                qr_c[jj, :, :k_eff] = tup[1]
                kc_arr[jj] = k_eff

            ql_q_flat = ql_q.transpose(0, 2, 1).reshape(len(q_act) * k_sub, dout)
            ql_c_flat = ql_c.transpose(0, 2, 1).reshape(len(c_act) * k_sub, dout)
            cross_l = (ql_q_flat @ ql_c_flat.T).reshape(len(q_act), k_sub, len(c_act), k_sub)
            ov_l = np.einsum("iajb,iajb->ij", cross_l, cross_l, dtype=np.float64)

            qr_q_flat = qr_q.transpose(0, 2, 1).reshape(len(q_act) * k_sub, din)
            qr_c_flat = qr_c.transpose(0, 2, 1).reshape(len(c_act) * k_sub, din)
            cross_r = (qr_q_flat @ qr_c_flat.T).reshape(len(q_act), k_sub, len(c_act), k_sub)
            ov_r = np.einsum("iajb,iajb->ij", cross_r, cross_r, dtype=np.float64)

            denom = np.maximum(kq_arr[:, None], kc_arr[None, :]).astype(np.float64)
            sum_out[np.ix_(q_idx, c_idx)] += ov_l / denom
            sum_in[np.ix_(q_idx, c_idx)] += ov_r / denom

            c_by_rank = defaultdict(list)
            for jj, (orig_j, tup) in enumerate(c_act):
                c_by_rank[tup[4].shape[0]].append((jj, orig_j, tup))
            for r_c, items in c_by_rank.items():
                c_sub_idx = np.array([orig_j for _, orig_j, _ in items], dtype=np.int64)
                qlf_c = np.stack([tup[2] * (tup[4][None, :] / math.sqrt(max(tup[5], 1e-30))) for _, _, tup in items])
                qrf_c = np.stack([tup[3] for _, _, tup in items])
                qlf_c_flat = qlf_c.transpose(0, 2, 1).reshape(len(items) * r_c, dout)
                qrf_c_flat = qrf_c.transpose(0, 2, 1).reshape(len(items) * r_c, din)
                cl_pq = (ql_q_flat @ qlf_c_flat.T).reshape(len(q_act), k_sub, len(items), r_c)
                cr_pq = (qr_q_flat @ qrf_c_flat.T).reshape(len(q_act), k_sub, len(items), r_c)
                bi_pq = np.einsum("iajr,ibjr->ijab", cl_pq, cr_pq, optimize=True)
                val_pq = np.einsum("ijab,ijab->ij", bi_pq, bi_pq, dtype=np.float64)
                sum_pq[np.ix_(q_idx, c_sub_idx)] += val_pq

            q_by_rank = defaultdict(list)
            for ii, (orig_i, tup) in enumerate(q_act):
                q_by_rank[tup[4].shape[0]].append((ii, orig_i, tup))
            for r_q, items in q_by_rank.items():
                q_sub_idx = np.array([orig_i for _, orig_i, _ in items], dtype=np.int64)
                qlf_q = np.stack([tup[2] * (tup[4][None, :] / math.sqrt(max(tup[5], 1e-30))) for _, _, tup in items])
                qrf_q = np.stack([tup[3] for _, _, tup in items])
                qlf_q_flat = qlf_q.transpose(0, 2, 1).reshape(len(items) * r_q, dout)
                qrf_q_flat = qrf_q.transpose(0, 2, 1).reshape(len(items) * r_q, din)
                cl_qp = (ql_c_flat @ qlf_q_flat.T).reshape(len(c_act), k_sub, len(items), r_q)
                cr_qp = (qr_c_flat @ qrf_q_flat.T).reshape(len(c_act), k_sub, len(items), r_q)
                bi_qp = np.einsum("jbir,jair->ijab", cl_qp, cr_qp, optimize=True)
                val_qp = np.einsum("ijab,ijab->ij", bi_qp, bi_qp, dtype=np.float64)
                sum_qp[np.ix_(q_sub_idx, c_idx)] += val_qp

        del chunk_decomps
        gc.collect()
        print(f"    modules {min(start+chunk_size, len(mod_items))}/{len(mod_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    valid = both > 0
    s_out = np.divide(sum_out, present, out=np.full((nq, nc), np.nan), where=valid)
    s_in = np.divide(sum_in, present, out=np.full((nq, nc), np.nan), where=valid)
    s_bi = 0.5 * (s_out + s_in)
    asym = np.divide(sum_pq - sum_qp, present, out=np.full((nq, nc), np.nan), where=valid)
    return {"output_subspace": s_out, "input_subspace": s_in, "bilateral_subspace": s_bi, "dir_energy_asym": asym}


def run_arch(arch: str):
    print(f"\n=== Running Full Public Gallery DC-Sub on {arch.upper()} ===")
    bound = read_json(PUBLIC / arch / "source/输入与库存.json")
    inv = read_json(R44 / arch / "库存与标签.json")
    origin = Path(read_json(PUBLIC / arch / "source/范围与覆盖.json")["weight_source"])
    scope = bench.scope(arch, origin)

    qids = list(dict.fromkeys(x["query"] for x in inv))
    cids = list(dict.fromkeys(c for x in inv for c in x["candidates"]))
    chunk_sz = 16 if arch == "sd15" else 24
    print(f"  {len(qids)} queries x {len(cids)} unique candidates, {len(scope)} modules (chunk={chunk_sz})...", flush=True)

    mats = compute_matrices_chunked(bound, qids, cids, scope, k_sub=4, chunk_size=chunk_sz)

    # Cross-verify output_subspace against archived R44 matrix
    with np.load(R44 / arch / "同库候选分数.npz") as r44_npz:
        r44_q = {v: i for i, v in enumerate(r44_npz["qids"])}
        r44_c = {v: j for j, v in enumerate(r44_npz["cids"])}
        r44_out = r44_npz["输出主方向4"][np.ix_([r44_q[q] for q in qids], [r44_c[c] for c in cids])]
        max_diff = float(np.nanmax(np.abs(mats["output_subspace"] - r44_out)))
        print(f"  Cross-check vs R44 archived 输出主方向4: max_abs_diff = {max_diff:.2e}", flush=True)

    mats["dc_sub_1.0"] = mats["bilateral_subspace"] + 1.0 * np.maximum(0.0, mats["dir_energy_asym"])
    mats["dc_sub_1.5"] = mats["bilateral_subspace"] + 1.5 * np.maximum(0.0, mats["dir_energy_asym"])

    q_map = {q: i for i, q in enumerate(qids)}
    c_map = {c: j for j, c in enumerate(cids)}

    methods = ("output_subspace", "input_subspace", "bilateral_subspace", "dc_sub_1.0", "dc_sub_1.5")
    arch_out = {"n_cal": sum(1 for x in inv if x["panel"] == "CAL" and x["scene"] == "P"),
                "n_test": sum(1 for x in inv if x["panel"] == "TEST" and x["scene"] == "P"),
                "methods": {}}

    for m in methods:
        mat = mats[m]
        cal_bg_all = []
        cal_empty_bg = []
        test_by_scene = defaultdict(list)
        dir_p_acc, dir_c_acc = [], []

        for case in inv:
            qi = q_map[case["query"]]
            truth = set(case["truth"])
            bg_idx = [c_map[c] for c in case["candidates"] if c not in truth]
            bg_vals = mat[qi, bg_idx]
            bg_max = float(np.max(bg_vals))
            if case["panel"] == "CAL":
                cal_bg_all.append(bg_max)
                if case["scene"] == "empty":
                    cal_empty_bg.append(bg_max)
            else:
                row = {"family": case["family"], "bg_max": bg_max}
                if case["scene"] == "P":
                    row["true"] = float(mat[qi, c_map[case["family"]]])
                    if m == "dc_sub_1.0":
                        dir_p_acc.append(float(mats["dir_energy_asym"][qi, c_map[case["family"]]]) > 0.0)
                elif case["scene"] == "C":
                    row["true"] = float(mat[qi, c_map[case["family"] + "/C"]])
                    if m == "dc_sub_1.0":
                        dir_c_acc.append(float(mats["dir_energy_asym"][qi, c_map[case["family"] + "/C"]]) > 0.0)
                test_by_scene[case["scene"]].append(row)

        tau_strict = float(max(cal_bg_all))
        cal_arr = np.sort(np.asarray(cal_empty_bg, dtype=np.float64))
        n_cal = len(cal_arr)
        tau_a5 = float(cal_arr[min(n_cal - 1, int(math.ceil(0.95 * (n_cal + 1))) - 1)])
        tau_a10 = float(cal_arr[min(n_cal - 1, int(math.ceil(0.90 * (n_cal + 1))) - 1)])

        p_pos = np.array([r["true"] for r in test_by_scene["P"]])
        c_pos = np.array([r["true"] for r in test_by_scene["C"]])
        e_neg = np.array([r["bg_max"] for r in test_by_scene["empty"]])
        p_bg_same = np.array([r["bg_max"] for r in test_by_scene["P"]])
        c_bg_same = np.array([r["bg_max"] for r in test_by_scene["C"]])

        met_p = eval_open_set(p_pos, e_neg)
        met_c = eval_open_set(c_pos, e_neg)

        m_res = {
            "tau_strict_cal": tau_strict,
            "tau_conformal_a5": tau_a5,
            "tau_conformal_a10": tau_a10,
            "strict_eval": {
                "C_recall": int(np.sum(c_pos > tau_strict)),
                "C_top1": int(np.sum(c_pos > c_bg_same)),
                "P_recall": int(np.sum(p_pos > tau_strict)),
                "P_only_recall": int(np.sum((p_pos > tau_strict) & (p_bg_same <= tau_strict))),
                "P_both_recall": int(np.sum((p_pos > tau_strict) & (p_bg_same > tau_strict))),
                "P_top1": int(np.sum(p_pos > p_bg_same)),
                "FPIR": int(np.sum(e_neg > tau_strict)),
            },
            "conformal_a5_eval": {
                "C_recall": int(np.sum(c_pos > tau_a5)),
                "P_recall": int(np.sum(p_pos > tau_a5)),
                "FPIR": int(np.sum(e_neg > tau_a5)),
            },
            "conformal_a10_eval": {
                "C_recall": int(np.sum(c_pos > tau_a10)),
                "P_recall": int(np.sum(p_pos > tau_a10)),
                "FPIR": int(np.sum(e_neg > tau_a10)),
            },
            "ancestor_open_set": met_p,
            "parent_open_set": met_c,
        }
        if m == "dc_sub_1.0":
            m_res["dir_acc_P_to_D"] = float(np.mean(dir_p_acc))
            m_res["dir_acc_C_to_D"] = float(np.mean(dir_c_acc))
        arch_out["methods"][m] = m_res
        se = m_res["strict_eval"]
        print(f"  [{m:18s}] tau={tau_strict:.4f} | C={se['C_recall']}/{arch_out['n_test']} "
              f"P={se['P_recall']}/{arch_out['n_test']} (only={se['P_only_recall']}, both={se['P_both_recall']}) "
              f"Top1={se['P_top1']}/{arch_out['n_test']} FPIR={se['FPIR']}/{arch_out['n_test']} | "
              f"P-AUC={met_p['auc']:.4f} FNIR@1%={met_p['fnir@fpir1']:.4f} "
              f"Conf5%(P={m_res['conformal_a5_eval']['P_recall']}, FPIR={m_res['conformal_a5_eval']['FPIR']})")
    return arch_out


def main():
    out = {}
    for arch in ("sd15", "sdxl"):
        out[arch] = run_arch(arch)
    (RES / "public_full_dc_sub.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved public_full_dc_sub.json")


if __name__ == "__main__":
    main()

"""Verify DC-Sub (S_bi + lam * max(0, Delta_dir)) and Directionality on the SD 1.5 Public Gallery
(real Civitai originals P -> C -> D vs unrelated real Civitai LoRAs of mixed ranks).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

PUBLIC = Path(r"G:\LoRA_相关实验\41_公开原版200与100续训")
sys.path.insert(0, str(PUBLIC))

import numpy as np
import torch
import bench_public as bench
from adapter_layout import bind

RES = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")


def load_public_decomp(path: Path, scope: dict, k_sub: int = 4):
    """Load canonical 128 SD 1.5 U-Net attention LoRA modules via bench_public's exact loader."""
    row = {"id": path.stem, "path": str(path), "arch": "sd15"}
    reader = bench.math.WeightFile(row, {})
    try:
        if any(stem.startswith(("input_blocks_", "middle_block_", "output_blocks_")) for stem in reader.layers):
            native = {value["base"]: value for value in reader.layers.values()}
            reader.layers.update({bench.math.canonical(key): native[stem] for key, stem in bind(native).items()})
        decomps = {}
        for key, (dout, din) in scope.items():
            if key not in reader.layers:
                continue
            pair = reader.layers[key]
            # Extract (A, B) with alpha scaling
            a_np = reader.tensor(pair["A"]).astype(np.float32)
            b_np = reader.tensor(pair["B"]).astype(np.float32)
            a = torch.from_numpy(a_np.reshape(a_np.shape[0], -1))
            b = torch.from_numpy(b_np.reshape(b_np.shape[0], -1))
            if a.shape[1] != din or b.shape[0] != dout or a.shape[0] != b.shape[1]:
                continue
            alpha = pair.get("alpha")
            if alpha is not None:
                scale = float(reader.tensor(alpha).item()) / float(a.shape[0])
                b = b * scale
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b)
            u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            if len(s) == 0 or s[0] <= 0:
                continue
            tol = float(s[0].item()) * max(dout, din) * 1.1920929e-7
            nrank = int((s > tol).sum().item())
            if nrank == 0:
                continue
            k_eff = min(k_sub, nrank)
            ql = qb @ u[:, :k_eff]
            qr = qa @ vh[:k_eff, :].T
            qlf = qb @ u[:, :nrank]
            qrf = qa @ vh[:nrank, :].T
            sf = s[:nrank]
            n2 = float((sf.double() ** 2).sum().item())
            decomps[key] = (ql, qr, qlf, qrf, sf, n2, k_eff)
    finally:
        reader.close()
    return decomps


def score_public_pair(dq, dp):
    s_out = s_in = s_pq = s_qp = 0.0
    n_mod = 0
    all_keys = set(dq.keys()) | set(dp.keys())
    for m in all_keys:
        in_q = m in dq
        in_p = m in dp
        if not in_q and not in_p:
            continue
        n_mod += 1
        if not (in_q and in_p):
            continue
        ql_q, qr_q, qlf_q, qrf_q, sq, n2_q, kq = dq[m]
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p, kp = dp[m]
        dk = max(kq, kp)
        s_out += float((ql_q.T @ ql_p).square().sum().item()) / dk
        s_in += float((qr_q.T @ qr_p).square().sum().item()) / dk
        bi_pq = ((ql_q.T @ qlf_p) * sp[None, :]) @ (qrf_p.T @ qr_q)
        bi_qp = ((ql_p.T @ qlf_q) * sq[None, :]) @ (qrf_q.T @ qr_p)
        s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)
    if n_mod == 0:
        return 0.0, 0.0, 0.0, 0.0
    so = s_out / n_mod
    si = s_in / n_mod
    bi = 0.5 * (so + si)
    asym = (s_pq - s_qp) / n_mod
    return so, si, bi, asym


def main():
    print("=== Validating DC-Sub on SD 1.5 Real Civitai Public Chains (mixed-rank gallery) ===")
    scope = bench.scope("sd15", None)
    manifest = json.loads((PUBLIC / "sd15/公开原版清单.json").read_text(encoding="utf-8-sig"))
    chains_dir = PUBLIC / "sd15/chains"
    # Find chains that have C and D safetensors
    valid = []
    for row in manifest:
        cid = row["id"]
        c_dir = chains_dir / cid
        p_path = Path(row["path"])
        c_candidates = list(c_dir.glob("*C*.safetensors")) + list(c_dir.glob("C/*.safetensors"))
        d_candidates = list(c_dir.glob("*D*.safetensors")) + list(c_dir.glob("D/*.safetensors"))
        if p_path.exists() and c_candidates and d_candidates:
            valid.append((cid, p_path, c_candidates[0], d_candidates[0]))
    print(f"Found {len(valid)} complete SD1.5 public chains (testing first 40 chains against 40-model mixed-rank gallery).")
    sub = valid[:40]
    p_decomps = [load_public_decomp(p, scope, k_sub=4) for _, p, _, _ in sub]
    d_decomps = [load_public_decomp(d, scope, k_sub=4) for _, _, _, d in sub]

    pos_bi, pos_dc, pos_asym = [], [], []
    neg_bi_max, neg_dc_max, neg_asym_max = [], [], []
    for i in range(len(sub)):
        so, si, bi, asym = score_public_pair(d_decomps[i], p_decomps[i])
        pos_bi.append(bi)
        pos_dc.append(bi + 1.0 * max(0.0, asym))
        pos_asym.append(asym)
        nb, nd, na = [], [], []
        for j in range(len(sub)):
            if i == j:
                continue
            _, _, b2, a2 = score_public_pair(d_decomps[i], p_decomps[j])
            nb.append(b2)
            nd.append(b2 + 1.0 * max(0.0, a2))
            na.append(a2)
        neg_bi_max.append(max(nb))
        neg_dc_max.append(max(nd))
        neg_asym_max.append(max(na))

    pos_bi, pos_dc, pos_asym = map(np.array, (pos_bi, pos_dc, pos_asym))
    neg_bi_max, neg_dc_max, neg_asym_max = map(np.array, (neg_bi_max, neg_dc_max, neg_asym_max))
    res = {
        "n_chains": len(sub),
        "pos_bi_median": float(np.median(pos_bi)),
        "pos_dc_median": float(np.median(pos_dc)),
        "pos_asym_median": float(np.median(pos_asym)),
        "neg_bi_max_median": float(np.median(neg_bi_max)),
        "neg_dc_max_median": float(np.median(neg_dc_max)),
        "neg_dc_max_overall": float(np.max(neg_dc_max)),
        "neg_asym_max_median": float(np.median(neg_asym_max)),
        "neg_asym_max_overall": float(np.max(neg_asym_max)),
        "bi_top1": int(np.sum(pos_bi > neg_bi_max)),
        "dc_top1": int(np.sum(pos_dc > neg_dc_max)),
        "dc_auc": float((np.sum(pos_dc[:, None] > neg_dc_max[None, :]) + 0.5 * np.sum(pos_dc[:, None] == neg_dc_max[None, :])) / (len(pos_dc) ** 2)),
    }
    print(json.dumps(res, indent=2))
    (RES / "public_sd15_dc_sub_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Two-stage coarse-to-fine retrieval & latency/memory benchmark on the 200-candidate SD 1.5 gallery.

Measures exact CPU build time, compact subspace index size (FP16 top-K singular bases vs raw FP32 factors),
and per-query screening latency for exact full-gallery DC-Sub vs two-stage coarse-to-fine screening.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import torch
from safetensors import safe_open

RES = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
R46 = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124")


def extract_compact_signature(path: Path, k_sub: int = 6):
    """Extract compact FP16 subspace signature (Q_L, Q_R, singular values) for 128 modules."""
    ql_list, qr_list, s_list = [], [], []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        mods = [k[:-len(".lora_A.weight")] for k in keys if k.endswith(".lora_A.weight")]
        for m in mods:
            a = f.get_tensor(f"{m}.lora_A.weight").float()
            b = f.get_tensor(f"{m}.lora_B.weight").float()
            qa, ra = torch.linalg.qr(a.T)
            qb, rb = torch.linalg.qr(b)
            u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            ql = (qb @ u[:, :k_sub]).half()
            qr = (qa @ vh[:k_sub, :].T).half()
            ql_list.append(ql)
            qr_list.append(qr)
            s_list.append(s[:k_sub].half())
    return ql_list, qr_list, s_list


def score_compact_pair(sig_q, sig_p, k_sub: int = 6, lam: float = 1.0):
    """Compute S_bi, Delta_dir, and S_DCA directly from compact FP16 signatures (no full-rank factors needed!)."""
    ql_q, qr_q, s_q = sig_q
    ql_p, qr_p, s_p = sig_p
    s_out = s_in = s_pq = s_qp = 0.0
    n_mod = len(ql_q)
    for i in range(n_mod):
        # Cast to float32 for accurate inner products
        lq, rq, sq = ql_q[i].float(), qr_q[i].float(), s_q[i].float()
        lp, rp, sp = ql_p[i].float(), qr_p[i].float(), s_p[i].float()
        cl = lq.T @ lp  # (k, k)
        cr = rq.T @ rp  # (k, k)
        s_out += float(cl.square().sum().item()) / k_sub
        s_in += float(cr.square().sum().item()) / k_sub
        # Top-K truncated bilateral containment approximation using compact FP16 bases
        n2_p = float((sp ** 2).sum().item()) + 1e-30
        n2_q = float((sq ** 2).sum().item()) + 1e-30
        bi_pq = (cl * sp[None, :]) @ cr.T
        bi_qp = (cl.T * sq[None, :]) @ cr
        s_pq += float(bi_pq.square().sum().item()) / n2_p
        s_qp += float(bi_qp.square().sum().item()) / n2_q
    s_bi = 0.5 * (s_out + s_in) / n_mod
    d_dir = (s_pq - s_qp) / n_mod
    return s_bi, d_dir, s_bi + lam * max(0.0, d_dir)


def main():
    print("=== Benchmarking Compact FP16 Subspace Index & Query Latency (200-candidate gallery) ===")
    train_dir = R46 / "training"
    # Collect 200 distinct R46 checkpoints as a 200-candidate gallery
    all_ckpts = sorted(train_dir.glob("R46-*_P/checkpoint-120/adapter_model.safetensors")) + \
                sorted(train_dir.glob("R46-*_C/checkpoint-120/adapter_model.safetensors")) + \
                sorted(train_dir.glob("R46-*_I3/checkpoint-120/adapter_model.safetensors"))
    gallery_paths = all_ckpts[:200]
    query_paths = sorted(train_dir.glob("R46-*_D/checkpoint-120/adapter_model.safetensors"))[:20]

    # Measure raw file size vs compact FP16 signature memory vs 64-byte SimHash sketch
    raw_bytes_per_model = gallery_paths[0].stat().st_size
    t0 = time.perf_counter()
    gallery_sigs = [extract_compact_signature(p, k_sub=6) for p in gallery_paths]
    build_sec = time.perf_counter() - t0

    sig_bytes_per_model = sum(t.element_size() * t.nelement() for grp in gallery_sigs[0] for t in grp)
    # Also compute a 256-bit (32-byte) SimHash sketch over output-subspace projection for Stage-1 coarse filter
    rng = torch.Generator().manual_seed(42)
    # Concatenate flattened top-1 left singular vectors across 128 modules -> dim D, project to 256 bits
    feat_dim = sum(t[:, 0].numel() for t in gallery_sigs[0][0])
    proj = torch.randn(feat_dim, 256, generator=rng)

    def to_sketch(sig):
        vec = torch.cat([t[:, 0].float() for t in sig[0]])
        bits = (vec @ proj) >= 0
        return np.packbits(bits.numpy().astype(np.uint8))

    t_sk0 = time.perf_counter()
    gallery_sketches = np.stack([to_sketch(s) for s in gallery_sigs])  # (200, 32)
    sketch_sec = time.perf_counter() - t_sk0

    # Measure per-query latency for: (a) full 200-cand exact DC-Sub, (b) Stage-1 sketch + Stage-2 Top-20 DC-Sub
    full_times, two_stage_times, q_encode_times = [], [], []
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    for qp in query_paths:
        tq0 = time.perf_counter()
        q_sig = extract_compact_signature(qp, k_sub=6)
        q_sk = to_sketch(q_sig)
        q_encode_times.append(time.perf_counter() - tq0)

        tf0 = time.perf_counter()
        _ = [score_compact_pair(q_sig, g_sig) for g_sig in gallery_sigs]
        full_times.append(time.perf_counter() - tf0)

        ts0 = time.perf_counter()
        ham = popcount_lut[np.bitwise_xor(gallery_sketches, q_sk[None, :])].sum(axis=1)
        top20 = np.argpartition(ham, 20)[:20]
        _ = [score_compact_pair(q_sig, gallery_sigs[i]) for i in top20]
        two_stage_times.append(time.perf_counter() - ts0)

    res = {
        "gallery_size": len(gallery_paths),
        "raw_safetensors_MB_per_model": round(raw_bytes_per_model / 1e6, 3),
        "compact_fp16_sig_MB_per_model": round(sig_bytes_per_model / 1e6, 3),
        "compact_fp16_index_200_MB": round(sig_bytes_per_model * 200 / 1e6, 2),
        "sketch_bytes_per_model": 32,
        "index_build_200_sec": round(build_sec, 3),
        "per_model_encode_ms": round(build_sec / 200 * 1000, 2),
        "query_encode_median_ms": round(float(np.median(q_encode_times)) * 1000, 2),
        "full_200_rerank_median_ms": round(float(np.median(full_times)) * 1000, 2),
        "two_stage_top20_median_ms": round(float(np.median(two_stage_times)) * 1000, 2),
        "speedup_ratio": round(float(np.median(full_times) / np.median(two_stage_times)), 2),
    }
    print(json.dumps(res, indent=2))
    (RES / "efficiency_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

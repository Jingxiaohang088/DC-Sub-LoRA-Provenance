"""Protocol v2 Pure-CPU SimHash Recall@M over 200 Real Public SD 1.5 Distractor Adapters.

Embeds each R47 query D_t (t in {60,120,240,360,480,600}, 15 families) and its true
Ancestor P & Parent C into 200 real Civitai SD 1.5 distractors strictly aligned to the
identical 128 U-Net attention projection modules.

Reports:
  - Primary sketch: paper's top-1 left singular vector per aligned module (raw AND sign-canonicalized)
  - Exploratory sketch: top-K=6 bilateral singular basis sketch
  Metrics: Recall@M (M in {5, 10, 20, 50}) and median rank out of 201 candidates.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision")
RES = ROOT / "results"
R47 = Path(r"G:\LoRA_相关实验\47_独立随机流与多步复验_20261125")
PUBLIC = Path(r"G:\LoRA_相关实验\41_公开原版200与100续训")

sys.path.insert(0, str(PUBLIC))
import bench_public as bench
from adapter_layout import unet_target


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


def sign_canon(v: torch.Tensor) -> torch.Tensor:
    """Fix arbitrary +/- sign of a singular vector via its max-magnitude component."""
    idx = int(torch.argmax(v.abs()).item())
    return -v if v[idx] < 0 else v


def compute_sketches_from_ab_map(ab_map: dict, canon_modules: list[str], proj1: torch.Tensor,
                                 projk: torch.Tensor, k_sub: int = 6):
    """Compute primary (raw top-1, canonical top-1) and exploratory (canonical top-K) 256-bit sketches."""
    v1_raw, v1_can, vk_can = [], [], []
    for m in canon_modules:
        if m not in ab_map:
            # Determine dim from caller? Pre-pad zeros cleanly if missing module in public distractor
            v1_raw.append(None)
            v1_can.append(None)
            vk_can.append(None)
            continue
        a, b = ab_map[m]
        if not (a.any() and b.any()):
            v1_raw.append(torch.zeros(b.shape[0], dtype=torch.float32))
            v1_can.append(torch.zeros(b.shape[0], dtype=torch.float32))
            vk_can.append(torch.zeros(b.shape[0] * k_sub, dtype=torch.float32))
            continue
        qa, ra = torch.linalg.qr(a.T, mode="reduced")
        qb, rb = torch.linalg.qr(b, mode="reduced")
        u, s, _ = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        ql = qb @ u  # (d_out, r)
        u1 = ql[:, 0]
        v1_raw.append(u1)
        v1_can.append(sign_canon(u1))
        k_eff = min(k_sub, ql.shape[1])
        cols = [sign_canon(ql[:, j]) for j in range(k_eff)]
        if k_eff < k_sub:
            cols.extend([torch.zeros_like(u1)] * (k_sub - k_eff))
        vk_can.append(torch.cat(cols))
    return v1_raw, v1_can, vk_can


def pack_sketch(vec: torch.Tensor, proj: torch.Tensor) -> np.ndarray:
    bits = (vec @ proj) >= 0
    return np.packbits(bits.numpy().astype(np.uint8))


def main():
    print("=== SimHash Recall@M in 200 Real Public SD 1.5 Distractor Gallery ===")
    scope = bench.scope("sd15", None)
    canon_modules = sorted(scope.keys())
    dims_out = [scope[m][0] for m in canon_modules]
    total_d1 = sum(dims_out)
    k_sub = 6

    # Map R47 safetensors keys -> canonical keys via bench.math.canonical
    sample_r47 = sorted((R47 / "training").glob("R47-*_D/checkpoint-120/adapter_model.safetensors"))[0]
    with safe_open(str(sample_r47), framework="pt", device="cpu") as f:
        r47_keys = sorted(k[:-len(".lora_A.weight")] for k in f.keys() if k.endswith(".lora_A.weight"))
    r47_to_canon = {bench.math.canonical(k): k for k in r47_keys}
    assert set(r47_to_canon.keys()) == set(canon_modules), "R47 & SD15 canonical scope mismatch!"

    rng = torch.Generator().manual_seed(20261128)
    proj1 = torch.randn(total_d1, 256, generator=rng)
    projk = torch.randn(total_d1 * k_sub, 256, generator=rng)

    def vecs_to_3sketches(v1_raw, v1_can, vk_can):
        def fill(lst, mult):
            out = []
            for item, d in zip(lst, dims_out):
                out.append(torch.zeros(d * mult, dtype=torch.float32) if item is None else item)
            return torch.cat(out)
        return (
            pack_sketch(fill(v1_raw, 1), proj1),
            pack_sketch(fill(v1_can, 1), proj1),
            pack_sketch(fill(vk_can, k_sub), projk),
        )

    # 1. Encode 200 public SD 1.5 distractors
    manifest = json.loads((PUBLIC / "sd15/公开原版清单.json").read_text(encoding="utf-8-sig"))[:200]
    pub_raw, pub_can, pub_k = [], [], []
    for idx, row in enumerate(manifest, 1):
        reader = open_reader(row)
        ab_map = {}
        try:
            for m in canon_modules:
                if m in reader.layers:
                    a0, b0 = bench.factors(reader, m, scope[m])
                    ab_map[m] = (torch.from_numpy(a0.astype(np.float32)), torch.from_numpy(b0.astype(np.float32)))
        finally:
            reader.close()
        s1r, s1c, skc = vecs_to_3sketches(*compute_sketches_from_ab_map(ab_map, canon_modules, proj1, projk, k_sub))
        pub_raw.append(s1r); pub_can.append(s1c); pub_k.append(skc)
        if idx % 50 == 0:
            print(f"  Encoded {idx}/200 public distractors", flush=True)
    pub_raw = np.stack(pub_raw)
    pub_can = np.stack(pub_can)
    pub_k = np.stack(pub_k)

    # 2. Encode R47 families (P, C, and D at 6 steps)
    tdir = R47 / "training"
    fams = sorted({p.name.rsplit("_", 1)[0] for p in tdir.iterdir() if p.is_dir() and p.name.endswith("_D")})
    steps = [60, 120, 240, 360, 480, 600]

    def load_r47_sketches(path: Path):
        ab_map = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for cm in canon_modules:
                rk = r47_to_canon[cm]
                ab_map[cm] = (f.get_tensor(f"{rk}.lora_A.weight").float(), f.get_tensor(f"{rk}.lora_B.weight").float())
        return vecs_to_3sketches(*compute_sketches_from_ab_map(ab_map, canon_modules, proj1, projk, k_sub))

    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    m_vals = (5, 10, 20, 50)
    variants = ("primary_top1_raw", "primary_top1_sign_canon", "exploratory_top6_sign_canon")
    results = {v: {"P": {}, "C": {}} for v in variants}

    p_sk = {f: load_r47_sketches(tdir / f"{f}_P/checkpoint-120/adapter_model.safetensors") for f in fams}
    c_sk = {f: load_r47_sketches(tdir / f"{f}_C/checkpoint-120/adapter_model.safetensors") for f in fams}

    for st in steps:
        ranks = {v: {"P": [], "C": []} for v in variants}
        for f in fams:
            q_sk = load_r47_sketches(tdir / f"{f}_D/checkpoint-{st}/adapter_model.safetensors")
            for vi, vname in enumerate(variants):
                bg_bank = (pub_raw, pub_can, pub_k)[vi]
                bg_dist = pop_lut[np.bitwise_xor(bg_bank, q_sk[vi][None, :])].sum(axis=1)
                for role, r_dict in (("P", p_sk), ("C", c_sk)):
                    t_dist = int(pop_lut[np.bitwise_xor(r_dict[f][vi], q_sk[vi])].sum())
                    # Rank among 201 candidates (1 true + 200 public distractors; ties broken pessimistically)
                    rank = 1 + int(np.sum(bg_dist <= t_dist))
                    ranks[vname][role].append(rank)
        for vname in variants:
            for role in ("P", "C"):
                rk_arr = np.array(ranks[vname][role])
                results[vname][role][str(st)] = {
                    "median_rank_of_201": float(np.median(rk_arr)),
                    **{f"recall@{m}": int(np.sum(rk_arr <= m)) for m in m_vals},
                }
        print(f"  step={st:3d} | Top1-Raw P R@20={results['primary_top1_raw']['P'][str(st)]['recall@20']}/15 | "
              f"Top1-Canon P R@20={results['primary_top1_sign_canon']['P'][str(st)]['recall@20']}/15 "
              f"(med_rk={results['primary_top1_sign_canon']['P'][str(st)]['median_rank_of_201']:.1f}) | "
              f"Top6-Canon P R@20={results['exploratory_top6_sign_canon']['P'][str(st)]['recall@20']}/15")

    (RES / "v2_simhash_200gallery_recall.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved v2_simhash_200gallery_recall.json")


if __name__ == "__main__":
    main()

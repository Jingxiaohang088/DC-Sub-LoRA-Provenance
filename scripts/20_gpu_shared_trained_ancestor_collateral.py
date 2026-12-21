"""Protocol v5 P0 GPU Experiment: Collateral Branches Forked from a Shared Trained Ancestor P (Collat-15).

Directly addresses the realistic community scenario where two independent users download the
same already-trained LoRA adapter P and continue fine-tuning along disjoint trajectories:
    Trained Ancestor P (120 steps on Pool A)
       ├── Branch 1 (Query chain):  P -> C1 (120 steps, Pool B1) -> D1_t (t in {120, 360, 600}, Pool C1)
       └── Branch 2 (Collateral):   P -> C2 (120 steps, Pool B2) -> D2_t (t in {120, 360, 600}, Pool C2)
    Independent Control U:          Z' -> J0 (120) -> J2 (120) -> J3 (120)

Evaluates for query D1_t (t = 120, 360, 600):
  1. True ancestor (P, C1) recall & Top-1 against collateral {C2, D2_t} and unrelated U.
  2. Collateral-branch (C2, D2_t) false-referral rate under frozen HardSib-60 threshold and
     under Leave-One-Family-Out (LOFO) collateral-aware calibration.
  3. Multi-relative coexistence referral-set quality (Precision, Recall, F1, Exact-Set Match)
     in gallery {P, C1, C2, D2_t, U}.
  4. True-ancestor-absent abstention in gallery {C2, D2_t, U} (both P and C1 omitted).

Crash-proof & auto-resumable: flushes CSV + summary JSON after every completed family.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from PIL import Image, ImageOps
from scipy.stats import beta as beta_dist
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer

BASE = r"D:\LoRA-hash_实验数据\03_训练与模型\SD15_官方_fp16_451f4fe"
IMG_ROOT = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124\images")
OUT_DIR = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_CSV = OUT_DIR / "v7_collat15_raw.csv"
SUM_JSON = OUT_DIR / "v7_collat15_summary.json"

# 15 balanced RGB families (5/domain, strictly disjoint from HardSib-60 CAL F01..04/P01..04/V01..04)
FAMILIES = [
    "R46-F05", "R46-P05", "R46-V05",
    "R46-F06", "R46-P06", "R46-V06",
    "R46-F07", "R46-P07", "R46-V07",
    "R46-F08", "R46-P08", "R46-V08",
    "R46-F09", "R46-P09", "R46-V09",
]
# Strictly disjoint donor pools for Branch 2 (C2, D2) and independent control U
DONORS = [
    "R46-F13", "R46-P13", "R46-V13",
    "R46-F14", "R46-P14", "R46-V14",
    "R46-F15", "R46-P15", "R46-V15",
    "R46-F16", "R46-P16", "R46-V16",
    "R46-F17", "R46-P17", "R46-V17",
]

PROMPTS = {
    "F": "a photograph of a flower",
    "P": "a photograph of a pet",
    "V": "a photograph of a vehicle",
}

SAVE_STEPS = (120, 360, 600)
FROZEN_TAU_BI = 0.7672
FROZEN_TAU_DC = 0.7678
FROZEN_TAU_OUT = 0.6208
FROZEN_TAU_COS = 0.8577  # reference only; LOFO also computed for every metric


def ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def load_rgb_tensors(pool_dir: Path, size: int = 256) -> torch.Tensor:
    imgs = sorted(pool_dir.glob("*.jpg")) + sorted(pool_dir.glob("*.png"))
    if len(imgs) < 20:
        raise FileNotFoundError(f"Expected >=20 images in {pool_dir}, found {len(imgs)}")
    tensors = []
    for p in imgs[:20]:
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        w, h = im.size
        scale = size / min(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        im = im.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - size) // 2, (nh - size) // 2
        im = im.crop((left, top, left + size, top + size))
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors)


def encode_pools(families: list[str], size: int = 256, batch_size: int = 4):
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to("cuda")
    vae.eval()
    tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    text_enc = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16).to("cuda")
    text_enc.eval()
    text_cache, latent_cache = {}, {}
    with torch.inference_mode():
        for code, prompt in PROMPTS.items():
            ids = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length,
                            truncation=True, return_tensors="pt").input_ids.to("cuda")
            text_cache[code] = text_enc(ids)[0].half().cpu()
        for fam in sorted(set(families)):
            for pool in ("A", "B", "C"):
                x = load_rgb_tensors(IMG_ROOT / fam / pool, size=size)
                lats = []
                for i in range(0, len(x), batch_size):
                    batch = x[i:i + batch_size].to("cuda", dtype=torch.float16)
                    lats.append((vae.encode(batch).latent_dist.mean * vae.config.scaling_factor).half().cpu())
                latent_cache[(fam, pool)] = torch.cat(lats, dim=0)
    del vae, text_enc, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return latent_cache, text_cache


def build_lora_unet(rank: int = 8):
    unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", variant="fp16", torch_dtype=torch.float16).to("cuda")
    unet.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=rank, target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                     lora_dropout=0.0, bias="none")
    unet = get_peft_model(unet, cfg)
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    scheduler = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")
    return unet, scheduler


def extract_lora_state(unet):
    return {k: v.detach().cpu().float().clone() for k, v in unet.named_parameters() if v.requires_grad}


def load_lora_state(unet, state: dict):
    with torch.no_grad():
        for k, v in unet.named_parameters():
            if v.requires_grad:
                v.copy_(state[k].to(v.device, dtype=v.dtype))


def make_init_state(unet, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    state = {}
    for k, v in unet.named_parameters():
        if not v.requires_grad:
            continue
        if ".lora_A." in k:
            bound = 1.0 / math.sqrt(v.shape[1])
            state[k] = torch.empty(v.shape, dtype=torch.float32).uniform_(-bound, bound, generator=g)
        else:
            state[k] = torch.zeros(v.shape, dtype=torch.float32)
    return state


def train_segment(unet, scheduler, init_state, latents_gpu, text_gpu, steps: int, seed: int,
                  lr: float = 1e-4, save_steps=()):
    load_lora_state(unet, init_state)
    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_imgs = latents_gpu.shape[0]
    lat_shape = (1, *latents_gpu.shape[1:])
    saved = {}
    for step in range(1, steps + 1):
        idx = int(torch.randint(n_imgs, (1,), generator=g))
        lat = latents_gpu[idx:idx + 1]
        noise = torch.randn(lat_shape, generator=g, dtype=torch.float32).to("cuda", dtype=torch.float16)
        ts = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=g).to("cuda")
        noisy = scheduler.add_noise(lat, noise, ts)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, ts, encoder_hidden_states=text_gpu).sample
            loss = F.mse_loss(pred.float(), noise.float())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if step in save_steps:
            saved[step] = extract_lora_state(unet)
    saved[steps] = extract_lora_state(unet)
    return saved


def decomp_state(state: dict, k_sub: int = 6):
    mods = sorted(k[:-len(".lora_A.default.weight")] for k in state if k.endswith(".lora_A.default.weight"))
    sa, sb = ".lora_A.default.weight", ".lora_B.default.weight"
    if not mods:
        mods = sorted(k[:-len(".lora_A.weight")] for k in state if k.endswith(".lora_A.weight"))
        sa, sb = ".lora_A.weight", ".lora_B.weight"
    out = {}
    tot_n2 = 0.0
    for m in mods:
        a = state[m + sa].float()
        b = state[m + sb].float()
        qa, ra = torch.linalg.qr(a.T)
        qb, rb = torch.linalg.qr(b)
        u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        ql = qb @ u[:, :k_sub]
        qr = qa @ vh[:k_sub, :].T
        qlf = qb @ u
        qrf = qa @ vh.T
        n2 = float((s.double() ** 2).sum().item())
        tot_n2 += n2
        out[m] = (ql, qr, qlf, qrf, s, n2)
    return out, math.sqrt(max(tot_n2, 1e-30))


def score_pair(dq, nq, dp, np_norm, k_sub: int = 6):
    s_out = s_in = s_pq = s_qp = s_cos = 0.0
    n_mod = len(dq)
    for m, (ql_q, qr_q, qlf_q, qrf_q, sq, n2_q) in dq.items():
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p = dp[m]
        s_out += float((ql_q.T @ ql_p).square().sum().item()) / k_sub
        s_in += float((qr_q.T @ qr_p).square().sum().item()) / k_sub
        bi_pq = ((ql_q.T @ qlf_p) * sp[None, :]) @ (qrf_p.T @ qr_q)
        bi_qp = ((ql_p.T @ qlf_q) * sq[None, :]) @ (qrf_q.T @ qr_p)
        s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)
        # Exact Frobenius cosine via thin SVD factors: <U_q, U_p>_F = tr((Q_L^q S_q Q_R^{qT})^T (Q_L^p S_p Q_R^{pT}))
        cl = (qlf_q.T @ qlf_p) * (sq[:, None] * sp[None, :])
        cr = qrf_q.T @ qrf_p
        ip = float((cl * cr).sum().item())
        s_cos += ip / max(math.sqrt(n2_q * n2_p), 1e-30)
    so = s_out / n_mod
    si = s_in / n_mod
    bi = 0.5 * (so + si)
    asym = (s_pq - s_qp) / n_mod
    dc = bi + max(0.0, asym)
    return {
        "layer_cosine": s_cos / n_mod,
        "output_subspace": so,
        "input_subspace": si,
        "bilateral_subspace": bi,
        "dir_energy_asym": asym,
        "dc_sub_1.0": dc,
        "lnr": math.log(nq / np_norm),
    }


def summarize_results(rows: list[dict]) -> dict:
    by_fs = defaultdict(dict)
    fams = []
    for r in rows:
        fam = r["family"]
        if fam not in fams:
            fams.append(fam)
        by_fs[(fam, int(r["D1_step"]))][r["role"]] = r

    n = len(fams)
    summary = {"n_families": n, "families": fams, "per_step": {}, "pooled_all_steps": {}}

    for st in SAVE_STEPS:
        st_out = {}
        for mkey, tau_frz in (
            ("layer_cosine", FROZEN_TAU_COS),
            ("output_subspace", FROZEN_TAU_OUT),
            ("bilateral_subspace", FROZEN_TAU_BI),
            ("dc_sub_1.0", FROZEN_TAU_DC),
        ):
            p_vals = np.array([float(by_fs[(f, st)]["P"][mkey]) for f in fams])
            c1_vals = np.array([float(by_fs[(f, st)]["C1"][mkey]) for f in fams])
            c2_vals = np.array([float(by_fs[(f, st)]["C2"][mkey]) for f in fams])
            d2_vals = np.array([float(by_fs[(f, st)]["D2"][mkey]) for f in fams])
            u_vals = np.array([float(by_fs[(f, st)]["U"][mkey]) for f in fams])
            col_max = np.maximum(c2_vals, d2_vals)
            neg_max = np.maximum(col_max, u_vals)

            # Directional annotations (Delta_dir)
            da_p = np.array([float(by_fs[(f, st)]["P"]["dir_energy_asym"]) for f in fams])
            da_c1 = np.array([float(by_fs[(f, st)]["C1"]["dir_energy_asym"]) for f in fams])
            da_c2 = np.array([float(by_fs[(f, st)]["C2"]["dir_energy_asym"]) for f in fams])
            da_d2 = np.array([float(by_fs[(f, st)]["D2"]["dir_energy_asym"]) for f in fams])

            # 1) Ranking (Top-1) against collateral {C2, D2, U}
            p_top1_vs_col = int(np.sum(p_vals > neg_max))
            p_top1_vs_d2 = int(np.sum(p_vals > d2_vals))
            c1_top1_vs_col = int(np.sum(c1_vals > neg_max))

            # 2) Frozen HardSib-60 threshold evaluation
            p_rec_frz = int(np.sum(p_vals > tau_frz))
            c1_rec_frz = int(np.sum(c1_vals > tau_frz))
            c2_fp_frz = int(np.sum(c2_vals > tau_frz))
            d2_fp_frz = int(np.sum(d2_vals > tau_frz))
            u_fp_frz = int(np.sum(u_vals > tau_frz))
            absent_fp_frz = int(np.sum(neg_max > tau_frz))
            # Mode 1 A_anc (Delta_dir >= 0) on frozen threshold
            c2_fp_anc = int(np.sum((c2_vals > tau_frz) & (da_c2 >= 0.0)))
            d2_fp_anc = int(np.sum((d2_vals > tau_frz) & (da_d2 >= 0.0)))
            absent_fp_anc = int(np.sum(((c2_vals > tau_frz) & (da_c2 >= 0.0)) | ((d2_vals > tau_frz) & (da_d2 >= 0.0)) | (u_vals > tau_frz)))

            # 3) Referral-set quality in coexistence gallery {P, C1, C2, D2, U} under frozen tau
            tp = fp = fn = exact = 0
            for i in range(n):
                ref = set()
                if p_vals[i] > tau_frz: ref.add("P")
                if c1_vals[i] > tau_frz: ref.add("C1")
                if c2_vals[i] > tau_frz: ref.add("C2")
                if d2_vals[i] > tau_frz: ref.add("D2")
                if u_vals[i] > tau_frz: ref.add("U")
                truth = {"P", "C1"}
                tp += len(ref & truth)
                fp += len(ref - truth)
                fn += len(truth - ref)
                exact += int(ref == truth)
            prec_frz = tp / (tp + fp) if (tp + fp) else 1.0
            rec_frz = tp / (tp + fn) if (tp + fn) else 0.0
            f1_frz = 2 * prec_frz * rec_frz / (prec_frz + rec_frz) if (prec_frz + rec_frz) else 0.0

            # 4) LOFO collateral-aware calibration (threshold = max collateral score across other n-1 families)
            lofo_p_rec = lofo_c1_rec = lofo_fp = 0
            lofo_tp = lofo_fp_cnt = lofo_fn = lofo_exact = 0
            if n >= 3:
                for i in range(n):
                    other_neg = np.delete(neg_max, i)
                    tau_i = float(np.max(other_neg))
                    lofo_p_rec += int(p_vals[i] > tau_i)
                    lofo_c1_rec += int(c1_vals[i] > tau_i)
                    lofo_fp += int(neg_max[i] > tau_i)
                    ref = set()
                    if p_vals[i] > tau_i: ref.add("P")
                    if c1_vals[i] > tau_i: ref.add("C1")
                    if c2_vals[i] > tau_i: ref.add("C2")
                    if d2_vals[i] > tau_i: ref.add("D2")
                    if u_vals[i] > tau_i: ref.add("U")
                    truth = {"P", "C1"}
                    lofo_tp += len(ref & truth)
                    lofo_fp_cnt += len(ref - truth)
                    lofo_fn += len(truth - ref)
                    lofo_exact += int(ref == truth)
            lofo_prec = lofo_tp / (lofo_tp + lofo_fp_cnt) if (lofo_tp + lofo_fp_cnt) else 1.0
            lofo_rec = lofo_tp / (lofo_tp + lofo_fn) if (lofo_tp + lofo_fn) else 0.0
            lofo_f1 = 2 * lofo_prec * lofo_rec / (lofo_prec + lofo_rec) if (lofo_prec + lofo_rec) else 0.0

            st_out[mkey] = {
                "medians": {
                    "P": round(float(np.median(p_vals)), 4),
                    "C1": round(float(np.median(c1_vals)), 4),
                    "C2": round(float(np.median(c2_vals)), 4),
                    "D2": round(float(np.median(d2_vals)), 4),
                    "U": round(float(np.median(u_vals)), 4),
                    "margin_P_minus_colmax": round(float(np.median(p_vals - col_max)), 4),
                    "margin_C1_minus_colmax": round(float(np.median(c1_vals - col_max)), 4),
                },
                "ranking": {
                    "P_top1_vs_all_col": f"{p_top1_vs_col}/{n}",
                    "P_top1_ci95": ci95(p_top1_vs_col, n),
                    "P_top1_vs_D2": f"{p_top1_vs_d2}/{n}",
                    "C1_top1_vs_all_col": f"{c1_top1_vs_col}/{n}",
                    "C1_top1_ci95": ci95(c1_top1_vs_col, n),
                },
                "frozen_hardsib_tau": {
                    "tau": tau_frz,
                    "P_rec": f"{p_rec_frz}/{n}", "C1_rec": f"{c1_rec_frz}/{n}",
                    "C2_fp": f"{c2_fp_frz}/{n}", "D2_fp": f"{d2_fp_frz}/{n}", "U_fp": f"{u_fp_frz}/{n}",
                    "absent_fpir_raw": f"{absent_fp_frz}/{n}",
                    "C2_fp_A_anc": f"{c2_fp_anc}/{n}", "D2_fp_A_anc": f"{d2_fp_anc}/{n}",
                    "absent_fpir_A_anc": f"{absent_fp_anc}/{n}",
                    "coexist_precision": round(prec_frz, 4), "coexist_recall": round(rec_frz, 4),
                    "coexist_f1": round(f1_frz, 4), "coexist_exact_set": f"{exact}/{n}",
                },
                "lofo_collateral_cal": {
                    "P_rec": f"{lofo_p_rec}/{n}", "C1_rec": f"{lofo_c1_rec}/{n}",
                    "absent_fpir": f"{lofo_fp}/{n}", "absent_fpir_ci95": ci95(lofo_fp, n),
                    "coexist_precision": round(lofo_prec, 4), "coexist_recall": round(lofo_rec, 4),
                    "coexist_f1": round(lofo_f1, 4), "coexist_exact_set": f"{lofo_exact}/{n}",
                },
            }
            if mkey == "dc_sub_1.0":
                st_out["delta_dir_stats"] = {
                    "P_med": round(float(np.median(da_p)), 5), "P_gt0": f"{int(np.sum(da_p > 0))}/{n}",
                    "C1_med": round(float(np.median(da_c1)), 5), "C1_gt0": f"{int(np.sum(da_c1 > 0))}/{n}",
                    "C2_med": round(float(np.median(da_c2)), 5), "C2_gt0": f"{int(np.sum(da_c2 > 0))}/{n}",
                    "D2_med": round(float(np.median(da_d2)), 5), "D2_gt0": f"{int(np.sum(da_d2 > 0))}/{n}",
                }
        summary["per_step"][f"step_{st}"] = st_out
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    existing_rows = []
    done_fams = set()
    if RAW_CSV.exists():
        with RAW_CSV.open("r", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
        done_fams = {r["family"] for r in existing_rows}

    remaining = [(i, fam, don) for i, (fam, don) in enumerate(zip(FAMILIES, DONORS)) if fam not in done_fams]
    print(f"=== Collat-15 Shared-Trained-Ancestor Collateral Benchmark: {len(done_fams)}/{len(FAMILIES)} done, {len(remaining)} remaining ===", flush=True)
    if args.dry_run:
        for i, fam, don in remaining:
            for pool in ("A", "B", "C"):
                assert (IMG_ROOT / fam / pool).exists(), f"Missing {fam}/{pool}"
                assert (IMG_ROOT / don / pool).exists(), f"Missing {don}/{pool}"
        print("Dry-run OK: all 15 family + 15 disjoint donor image pools verified.")
        return

    if not remaining:
        summary = summarize_results(existing_rows)
        SUM_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Already complete; refreshed summary JSON.")
        return

    all_needed = [fam for _, fam, _ in remaining] + [don for _, _, don in remaining]
    t_enc = time.perf_counter()
    print(f"Pre-encoding 256px RGB latents for {len(set(all_needed))} pools...", flush=True)
    lat_cache, text_cache = encode_pools(all_needed, size=256)
    print(f"Encoded in {time.perf_counter()-t_enc:.1f}s. Loading FP16 U-Net + Rank-8 LoRA...", flush=True)
    unet, scheduler = build_lora_unet(rank=8)

    fieldnames = [
        "family", "donor", "domain", "D1_step", "role",
        "layer_cosine", "output_subspace", "input_subspace",
        "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0", "lnr",
    ]
    rows = list(existing_rows)

    for f_idx, fam, don in remaining:
        t0 = time.perf_counter()
        dom = fam.split("-")[1][0]
        base_seed = 990000 + 1000 * f_idx
        txt = text_cache[dom].to("cuda")
        lat_a = lat_cache[(fam, "A")].to("cuda")
        lat_b1 = lat_cache[(fam, "B")].to("cuda")
        lat_c1 = lat_cache[(fam, "C")].to("cuda")
        lat_b2 = lat_cache[(don, "B")].to("cuda")
        lat_c2 = lat_cache[(don, "C")].to("cuda")
        lat_ua = lat_cache[(don, "A")].to("cuda")

        # Shared trained ancestor P (120 steps on Pool A)
        z_state = make_init_state(unet, base_seed + 1)
        p_state = train_segment(unet, scheduler, z_state, lat_a, txt, steps=120, seed=base_seed + 11)[120]

        # Branch 1 (Query lineage): P -> C1 (120 steps, Pool B1) -> D1 (120, 360, 600 steps, Pool C1)
        c1_state = train_segment(unet, scheduler, p_state, lat_b1, txt, steps=120, seed=base_seed + 21)[120]
        d1_states = train_segment(unet, scheduler, c1_state, lat_c1, txt, steps=600, seed=base_seed + 31, save_steps=SAVE_STEPS)

        # Branch 2 (Collateral fork from SAME trained P): P -> C2 (120 steps, Pool B2) -> D2 (120, 360, 600 steps, Pool C2)
        c2_state = train_segment(unet, scheduler, p_state, lat_b2, txt, steps=120, seed=base_seed + 221)[120]
        d2_states = train_segment(unet, scheduler, c2_state, lat_c2, txt, steps=600, seed=base_seed + 231, save_steps=SAVE_STEPS)

        # Unrelated control U from independent Z' (120 -> 120 -> 120)
        zp_state = make_init_state(unet, base_seed + 501)
        j0_state = train_segment(unet, scheduler, zp_state, lat_ua, txt, steps=120, seed=base_seed + 511)[120]
        j2_state = train_segment(unet, scheduler, j0_state, lat_b2, txt, steps=120, seed=base_seed + 521)[120]
        u_state = train_segment(unet, scheduler, j2_state, lat_c2, txt, steps=120, seed=base_seed + 531)[120]

        # Decompose on CPU
        dp, np_n = decomp_state(p_state, k_sub=6)
        dc1, nc1_n = decomp_state(c1_state, k_sub=6)
        dc2, nc2_n = decomp_state(c2_state, k_sub=6)
        du, nu_n = decomp_state(u_state, k_sub=6)

        for st in SAVE_STEPS:
            dq, nq_n = decomp_state(d1_states[st], k_sub=6)
            dd2, nd2_n = decomp_state(d2_states[st], k_sub=6)
            cands = {"P": (dp, np_n), "C1": (dc1, nc1_n), "C2": (dc2, nc2_n), "D2": (dd2, nd2_n), "U": (du, nu_n)}
            for role, (d_c, n_c) in cands.items():
                sc = score_pair(dq, nq_n, d_c, n_c, k_sub=6)
                rows.append({
                    "family": fam, "donor": don, "domain": dom, "D1_step": st, "role": role,
                    **{k: round(v, 6) for k, v in sc.items()},
                })

        # Flush CSV + summary after every completed family
        with RAW_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        summary = summarize_results(rows)
        SUM_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        s600 = summary["per_step"]["step_600"]["dc_sub_1.0"]
        b600 = summary["per_step"]["step_600"]["bilateral_subspace"]
        print(f"  [Collat {summary['n_families']:2d}/15] {fam} (donor={don}) done in {time.perf_counter()-t0:.1f}s | "
              f"step600 P_Top1: Bi={b600['ranking']['P_top1_vs_all_col']}, DC={s600['ranking']['P_top1_vs_all_col']} "
              f"(LOFO P={s600['lofo_collateral_cal']['P_rec']}, C1={s600['lofo_collateral_cal']['C1_rec']}, FP={s600['lofo_collateral_cal']['absent_fpir']})",
              flush=True)

        del z_state, p_state, c1_state, d1_states, c2_state, d2_states, zp_state, j0_state, j2_state, u_state
        del dp, dc1, dc2, du, dq, dd2
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== Collat-15 COMPLETE -> {SUM_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

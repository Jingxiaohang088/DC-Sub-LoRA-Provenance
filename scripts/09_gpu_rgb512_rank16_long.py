"""GPU Experiment B: Realistic Modern Setting — 512x512 Full-Color RGB, Rank-16, Long Continuation (up to 1,200 steps).

Tests whether geometric provenance screening and Drift-Compensated Asymmetric Subspace (DC-Sub)
hold under modern high-resolution RGB fine-tuning with higher rank (r=16, alpha=16, K=12) and
long continuation trajectories (checkpoints at 120, 300, 600, 900, 1200 steps).

Runs 6 balanced RGB families (2 flowers, 2 pets, 2 vehicles) with:
  - True chain: Z -> P(120) -> C(120) -> D(120, 300, 600, 900, 1200)
  - Independent-stream same-init sibling: Z -> I0(120) -> I2_ind(120) -> I3_ind(120, 600)
  - Different-init independent-stream sibling: Z' -> J0(120) -> J2(120) -> J3(120, 600)
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer

BASE = r"D:\LoRA-hash_实验数据\03_训练与模型\SD15_官方_fp16_451f4fe"
IMG_ROOT = Path(r"G:\LoRA_相关实验\46_全新同初始化家族复验_20261124\images")
OUT_DIR = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DOMAIN_PROMPTS = {
    "F": "a high-resolution color photograph of a flower",
    "P": "a high-resolution color photograph of a pet",
    "V": "a high-resolution color photograph of a vehicle",
}


def load_rgb_tensors(pool_dir: Path, size: int = 512):
    imgs = sorted(pool_dir.glob("*.jpg")) + sorted(pool_dir.glob("*.png"))
    tensors = []
    for p in imgs[:20]:
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        w, h = im.size
        scale = size / min(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        im = im.resize((nw, nh), Image.BICUBIC)
        left = (nw - size) // 2
        top = (nh - size) // 2
        im = im.crop((left, top, left + size, top + size))
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors)


def encode_pools(families: list[str], size: int = 512):
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to("cuda")
    vae.eval()
    tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    text_enc = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16).to("cuda")
    text_enc.eval()

    text_cache = {}
    latent_cache = {}
    with torch.inference_mode():
        for code, prompt in DOMAIN_PROMPTS.items():
            ids = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length,
                            truncation=True, return_tensors="pt").input_ids.to("cuda")
            text_cache[code] = text_enc(ids)[0].half().cpu()
        for fam in families:
            for pool in ("A", "B", "C"):
                x = load_rgb_tensors(IMG_ROOT / fam / pool, size=size)
                lats = []
                for i in range(0, len(x), 2):
                    batch = x[i:i+2].to("cuda", dtype=torch.float16)
                    lats.append((vae.encode(batch).latent_dist.mean * vae.config.scaling_factor).half().cpu())
                latent_cache[(fam, pool)] = torch.cat(lats, dim=0)
    del vae, text_enc, tokenizer
    torch.cuda.empty_cache()
    return latent_cache, text_cache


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
            din = v.shape[1]
            bound = 1.0 / math.sqrt(din)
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
        lat = latents_gpu[idx:idx+1]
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


def decomp_state(state: dict, k_sub: int = 12):
    mods = sorted(k[:-len(".lora_A.default.weight")] for k in state if k.endswith(".lora_A.default.weight"))
    if not mods:
        mods = sorted(k[:-len(".lora_A.weight")] for k in state if k.endswith(".lora_A.weight"))
        suffix_a, suffix_b = ".lora_A.weight", ".lora_B.weight"
    else:
        suffix_a, suffix_b = ".lora_A.default.weight", ".lora_B.default.weight"
    out = {}
    for m in mods:
        a = state[m + suffix_a]
        b = state[m + suffix_b]
        qa, ra = torch.linalg.qr(a.T)
        qb, rb = torch.linalg.qr(b)
        u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        ql = qb @ u[:, :k_sub]
        qr = qa @ vh[:k_sub, :].T
        qlf = qb @ u
        qrf = qa @ vh.T
        n2 = float((s.double() ** 2).sum().item())
        out[m] = (ql, qr, qlf, qrf, s, n2)
    return out


def score_pair(dq, dp, k_sub: int = 12):
    s_cos = s_out = s_in = s_pq = s_qp = 0.0
    n_mod = len(dq)
    for m, (ql_q, qr_q, qlf_q, qrf_q, sq, n2_q) in dq.items():
        ql_p, qr_p, qlf_p, qrf_p, sp, n2_p = dp[m]
        s_out += float((ql_q.T @ ql_p).square().sum().item()) / k_sub
        s_in += float((qr_q.T @ qr_p).square().sum().item()) / k_sub
        cl = qlf_q.T @ qlf_p
        cr = qrf_q.T @ qrf_p
        ip = float(((sq[:, None] * sp[None, :]) * cl * cr).sum().item())
        s_cos += ip / math.sqrt(max(n2_q * n2_p, 1e-30))
        bi_pq = ((ql_q.T @ qlf_p) * sp[None, :]) @ (qrf_p.T @ qr_q)
        bi_qp = ((ql_p.T @ qlf_q) * sq[None, :]) @ (qrf_q.T @ qr_p)
        s_pq += float(bi_pq.square().sum().item()) / max(n2_p, 1e-30)
        s_qp += float(bi_qp.square().sum().item()) / max(n2_q, 1e-30)
    so = s_out / n_mod
    si = s_in / n_mod
    bi = 0.5 * (so + si)
    asym = (s_pq - s_qp) / n_mod
    return {
        "layer_cosine": s_cos / n_mod,
        "output_subspace": so,
        "input_subspace": si,
        "bilateral_subspace": bi,
        "dir_energy_asym": asym,
        "dc_sub_1.0": bi + 1.0 * max(0.0, asym),
        "dc_sub_1.5": bi + 1.5 * max(0.0, asym),
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    families = ["R46-F09", "R46-F10", "R46-P09", "R46-P10", "R46-V09", "R46-V10"]
    q_steps = (120, 300, 600, 900, 1200)
    print("=== GPU Experiment B: 512x512 Full-Color RGB, Rank-16, Long Continuation (up to 1200 steps) ===", flush=True)
    t_all = time.perf_counter()
    lat_cache, txt_cache = encode_pools(families, size=512)
    print(f"Encoded 512x512 RGB latents in {time.perf_counter() - t_all:.1f}s", flush=True)

    unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", variant="fp16", torch_dtype=torch.float16).to("cuda")
    unet.requires_grad_(False)
    cfg = LoraConfig(r=16, lora_alpha=16, target_modules=["to_q", "to_k", "to_v", "to_out.0"], lora_dropout=0.0, bias="none")
    unet = get_peft_model(unet, cfg)
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    scheduler = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")

    rows = []
    for f_idx, fam in enumerate(families):
        t_f = time.perf_counter()
        dom = fam.split("-")[1][0]
        txt = txt_cache[dom].to("cuda")
        lats = {p: lat_cache[(fam, p)].to("cuda") for p in ("A", "B", "C")}
        base_seed = 950_000 + f_idx * 1000
        Z = make_init_state(unet, base_seed + 1)
        Z2 = make_init_state(unet, base_seed + 2)

        # True chain up to 1200 steps
        P_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, base_seed + 101)[120]
        C_st = train_segment(unet, scheduler, P_st, lats["B"], txt, 120, base_seed + 103)[120]
        D_ckpts = train_segment(unet, scheduler, C_st, lats["C"], txt, 1200, base_seed + 104, save_steps=(120, 300, 600, 900))

        # Independent-stream same-init sibling (I_ind)
        I0_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, base_seed + 201)[120]
        I2_st = train_segment(unet, scheduler, I0_st, lats["B"], txt, 120, base_seed + 203)[120]
        I3_ckpts = train_segment(unet, scheduler, I2_st, lats["C"], txt, 600, base_seed + 204, save_steps=(120,))

        # Different-init independent-stream sibling (J)
        J0_st = train_segment(unet, scheduler, Z2, lats["A"], txt, 120, base_seed + 301)[120]
        J2_st = train_segment(unet, scheduler, J0_st, lats["B"], txt, 120, base_seed + 303)[120]
        J3_ckpts = train_segment(unet, scheduler, J2_st, lats["C"], txt, 600, base_seed + 304, save_steps=(120,))

        cands = {
            "P": decomp_state(P_st, k_sub=12),
            "C": decomp_state(C_st, k_sub=12),
            "Iind_120": decomp_state(I3_ckpts[120], k_sub=12),
            "Iind_600": decomp_state(I3_ckpts[600], k_sub=12),
            "J_120": decomp_state(J3_ckpts[120], k_sub=12),
            "J_600": decomp_state(J3_ckpts[600], k_sub=12),
        }
        for st in q_steps:
            dq = decomp_state(D_ckpts[st], k_sub=12)
            for role, dp in cands.items():
                sc = score_pair(dq, dp, k_sub=12)
                rows.append({"family": fam, "domain": dom, "D_step": st, "role": role, **sc})
        print(f"  Finished 512px RGB Rank-16 family {f_idx+1}/{len(families)} ({fam}) in {time.perf_counter()-t_f:.1f}s", flush=True)

    with (OUT_DIR / "rgb512_rank16_long_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for m in ("layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0", "dc_sub_1.5"):
        summary[m] = {}
        print(f"\n  Metric: {m}")
        for st in q_steps:
            p_v = np.array([next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "P") for f in families])
            c_v = np.array([next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "C") for f in families])
            ind_v = np.array([max(next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "Iind_120"),
                                  next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "Iind_600")) for f in families])
            j_v = np.array([max(next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "J_120"),
                                next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "J_600")) for f in families])
            summary[m][str(st)] = {
                "P_med": float(np.median(p_v)), "P_min": float(np.min(p_v)),
                "C_med": float(np.median(c_v)),
                "Iind_med": float(np.median(ind_v)), "Iind_max": float(np.max(ind_v)),
                "J_med": float(np.median(j_v)),
                "Top1_Iind": int(np.sum(p_v > ind_v)), "Top1_J": int(np.sum(p_v > j_v)),
            }
            if m == "dir_energy_asym":
                print(f"    step={st:4d}: P->D={np.median(p_v):+.4f} ({int(np.sum(p_v>0))}/6), C->D={np.median(c_v):+.4f} ({int(np.sum(c_v>0))}/6)")
            else:
                print(f"    step={st:4d}: P={np.median(p_v):.4f} (min={np.min(p_v):.4f}) | C={np.median(c_v):.4f} | "
                      f"Iind={np.median(ind_v):.4f} (max={np.max(ind_v):.4f}) | J={np.median(j_v):.4f} | Top1(Iind)={int(np.sum(p_v>ind_v))}/6")

    (OUT_DIR / "rgb512_rank16_long_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE 512px RGB Rank-16 Long Continuation in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

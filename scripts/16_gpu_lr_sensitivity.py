"""Protocol v2 GPU Experiment: Downstream Learning-Rate Sensitivity (3 RGB Families x 3 LRs).

Design (frozen before execution):
  - 3 balanced 256x256 full-color RGB families (R46-F05, R46-P05, R46-V05), rank=8, alpha=8.
  - Stage 1 (P, I0, J0; 120 steps) is trained ONCE per family at lr=1e-4 and shared across
    all three downstream learning rates (realistic scenario: upstream adapter trained at 1e-4,
    downstream user continues with their chosen lr).
  - Downstream stages (C 120 -> D 600 saving {60,120,240,360,480,600}; plus I2_ind -> I3_ind
    and J2 -> J3 saving {120,600}) are trained for lr in {5e-5, 1e-4, 3e-4}.
  - Fixed lambda=1.0 (untuned). Pre-specified failure criterion: Top-1 < 3/3 or median margin <= 0.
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
    "F": "a photograph of a flower",
    "P": "a photograph of a pet",
    "V": "a photograph of a vehicle",
}


def load_rgb_tensors(pool_dir: Path, size: int = 256):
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


def encode_pools(families: list[str], size: int = 256):
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to("cuda")
    vae.eval()
    tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    text_enc = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16).to("cuda")
    text_enc.eval()
    text_cache, latent_cache = {}, {}
    with torch.inference_mode():
        for code, prompt in DOMAIN_PROMPTS.items():
            ids = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length,
                            truncation=True, return_tensors="pt").input_ids.to("cuda")
            text_cache[code] = text_enc(ids)[0].half().cpu()
        for fam in families:
            for pool in ("A", "B", "C"):
                x = load_rgb_tensors(IMG_ROOT / fam / pool, size=size)
                lats = []
                for i in range(0, len(x), 4):
                    batch = x[i:i+4].to("cuda", dtype=torch.float16)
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
            bound = 1.0 / math.sqrt(v.shape[1])
            state[k] = torch.empty(v.shape, dtype=torch.float32).uniform_(-bound, bound, generator=g)
        else:
            state[k] = torch.zeros(v.shape, dtype=torch.float32)
    return state


def train_segment(unet, scheduler, init_state, latents_gpu, text_gpu, steps: int, seed: int,
                  lr: float, save_steps=()):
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


def decomp_state(state: dict, k_sub: int = 6):
    mods = sorted(k[:-len(".lora_A.default.weight")] for k in state if k.endswith(".lora_A.default.weight"))
    sa, sb = ".lora_A.default.weight", ".lora_B.default.weight"
    if not mods:
        mods = sorted(k[:-len(".lora_A.weight")] for k in state if k.endswith(".lora_A.weight"))
        sa, sb = ".lora_A.weight", ".lora_B.weight"
    out = {}
    for m in mods:
        a, b = state[m + sa], state[m + sb]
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


def score_pair(dq, dp, k_sub: int = 6):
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
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    families = ["R46-F05", "R46-P05", "R46-V05"]
    lrs = [5e-5, 1e-4, 3e-4]
    q_steps = (60, 120, 240, 360, 480, 600)

    print("=== Protocol v2 GPU Exp: Downstream LR Sensitivity (3 RGB Families x 3 LRs) ===", flush=True)
    t_all = time.perf_counter()
    lat_cache, txt_cache = encode_pools(families, size=256)

    unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", variant="fp16", torch_dtype=torch.float16).to("cuda")
    unet.requires_grad_(False)
    cfg = LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], lora_dropout=0.0, bias="none")
    unet = get_peft_model(unet, cfg)
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    scheduler = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")

    rows = []
    for f_idx, fam in enumerate(families):
        dom = fam.split("-")[1][0]
        txt = txt_cache[dom].to("cuda")
        lats = {p: lat_cache[(fam, p)].to("cuda") for p in ("A", "B", "C")}
        bseed = 980_000 + f_idx * 1000
        Z = make_init_state(unet, bseed + 1)
        Z2 = make_init_state(unet, bseed + 2)

        # Stage 1 fixed at lr=1e-4 and shared across all 3 downstream learning rates
        P_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, bseed + 101, lr=1e-4)[120]
        I0_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, bseed + 102, lr=1e-4)[120]
        J0_st = train_segment(unet, scheduler, Z2, lats["A"], txt, 120, bseed + 103, lr=1e-4)[120]
        dp_P = decomp_state(P_st)

        for lr_idx, lr in enumerate(lrs):
            tf = time.perf_counter()
            s_off = lr_idx * 20
            C_st = train_segment(unet, scheduler, P_st, lats["B"], txt, 120, bseed + 201 + s_off, lr=lr)[120]
            D_ck = train_segment(unet, scheduler, C_st, lats["C"], txt, 600, bseed + 202 + s_off, lr=lr, save_steps=(60, 120, 240, 360, 480))
            I2_st = train_segment(unet, scheduler, I0_st, lats["B"], txt, 120, bseed + 301 + s_off, lr=lr)[120]
            I3_ck = train_segment(unet, scheduler, I2_st, lats["C"], txt, 600, bseed + 302 + s_off, lr=lr, save_steps=(120,))
            J2_st = train_segment(unet, scheduler, J0_st, lats["B"], txt, 120, bseed + 401 + s_off, lr=lr)[120]
            J3_ck = train_segment(unet, scheduler, J2_st, lats["C"], txt, 600, bseed + 402 + s_off, lr=lr, save_steps=(120,))

            cands = {
                "P": dp_P,
                "C": decomp_state(C_st),
                "Iind_120": decomp_state(I3_ck[120]),
                "Iind_600": decomp_state(I3_ck[600]),
                "J_120": decomp_state(J3_ck[120]),
                "J_600": decomp_state(J3_ck[600]),
            }
            for st in q_steps:
                dq = decomp_state(D_ck[st])
                for role, dp in cands.items():
                    sc = score_pair(dq, dp)
                    rows.append({"family": fam, "domain": dom, "lr": f"{lr:.0e}", "D_step": st, "role": role, **sc})
            print(f"  [{fam}] lr={lr:.0e} finished in {time.perf_counter()-tf:.1f}s", flush=True)

    with (OUT_DIR / "v2_gpu_lr_sensitivity_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for lr in lrs:
        lr_s = f"{lr:.0e}"
        summary[lr_s] = {"steps": {}}
        for st in q_steps:
            st_d = {}
            for m in ("layer_cosine", "output_subspace", "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0"):
                pv = [next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "P") for f in families]
                ind = [max(next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "Iind_120"),
                           next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "Iind_600")) for f in families]
                jv = [max(next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "J_120"),
                          next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "J_600")) for f in families]
                margins = [p - b for p, b in zip(pv, ind)]
                t1_ind = sum(1 for p, b in zip(pv, ind) if p > b)
                st_d[m] = {
                    "P_med": float(np.median(pv)), "Iind_med": float(np.median(ind)), "J_med": float(np.median(jv)),
                    "margin_med": float(np.median(margins)), "Top1_Iind": t1_ind,
                    "failed_criterion": (t1_ind < 3 or float(np.median(margins)) <= 0.0),
                }
            summary[lr_s]["steps"][str(st)] = st_d
        # Drift reduction & leave-one-family-out reference threshold recall for DC-Sub (lambda=1.0) vs Bilateral
        bi_60 = summary[lr_s]["steps"]["60"]["bilateral_subspace"]["P_med"]
        bi_600 = summary[lr_s]["steps"]["600"]["bilateral_subspace"]["P_med"]
        dc_60 = summary[lr_s]["steps"]["60"]["dc_sub_1.0"]["P_med"]
        dc_600 = summary[lr_s]["steps"]["600"]["dc_sub_1.0"]["P_med"]
        bi_drift = bi_600 - bi_60
        dc_drift = dc_600 - dc_60
        dd_peak_step = max(q_steps, key=lambda s: summary[lr_s]["steps"][str(s)]["dir_energy_asym"]["P_med"])
        # LOFO reference threshold recall across 3 families x 6 steps = 18 queries
        lofo_rec_dc, lofo_fpir_dc, lofo_rec_bi, lofo_fpir_bi = 0, 0, 0, 0
        for held in families:
            cal_f = [f for f in families if f != held]
            for m_key, is_dc in (("dc_sub_1.0", True), ("bilateral_subspace", False)):
                cal_neg = [max(next(r[m_key] for r in rows if r["family"] == cf and r["lr"] == lr_s and r["D_step"] == st and r["role"] == rl)
                               for rl in ("Iind_120", "Iind_600", "J_120", "J_600"))
                           for cf in cal_f for st in q_steps]
                tau = max(cal_neg)
                for st in q_steps:
                    p_sc = next(r[m_key] for r in rows if r["family"] == held and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "P")
                    bg_sc = max(next(r[m_key] for r in rows if r["family"] == held and r["lr"] == lr_s and r["D_step"] == st and r["role"] == rl)
                                for rl in ("Iind_120", "Iind_600"))
                    if is_dc:
                        lofo_rec_dc += int(p_sc > tau); lofo_fpir_dc += int(bg_sc > tau)
                    else:
                        lofo_rec_bi += int(p_sc > tau); lofo_fpir_bi += int(bg_sc > tau)
        summary[lr_s]["aggregate"] = {
            "bi_drift_60_to_600": bi_drift,
            "dc_drift_60_to_600": dc_drift,
            "drift_reduction_pct": (1.0 - abs(dc_drift) / max(abs(bi_drift), 1e-9)) * 100.0,
            "delta_dir_peak_step": dd_peak_step,
            "delta_dir_peak_val": summary[lr_s]["steps"][str(dd_peak_step)]["dir_energy_asym"]["P_med"],
            "lofo_ref_dc_rec_of_18": lofo_rec_dc,
            "lofo_ref_dc_fpir_of_18": lofo_fpir_dc,
            "lofo_ref_bi_rec_of_18": lofo_rec_bi,
            "lofo_ref_bi_fpir_of_18": lofo_fpir_bi,
            "any_step_failed_dc": any(summary[lr_s]["steps"][str(s)]["dc_sub_1.0"]["failed_criterion"] for s in q_steps),
        }
        ag = summary[lr_s]["aggregate"]
        print(f"\n  [LR={lr_s}] BiDrift={bi_drift:+.4f} -> DCDrift={dc_drift:+.4f} (red={ag['drift_reduction_pct']:.1f}%) | "
              f"DeltaDir peak@{dd_peak_step}={ag['delta_dir_peak_val']:+.4f} | "
              f"LOFO ref: Bi={lofo_rec_bi}/18(F={lofo_fpir_bi}), DC={lofo_rec_dc}/18(F={lofo_fpir_dc}) | "
              f"AnyStepFail={ag['any_step_failed_dc']}")

    (OUT_DIR / "v2_gpu_lr_sensitivity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE GPU LR Sensitivity in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

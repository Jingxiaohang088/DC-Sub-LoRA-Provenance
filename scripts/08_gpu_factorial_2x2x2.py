"""GPU Experiment A: Full 2 x 2 x 2 Sibling Confounder Factorial Ablation.

Disentangles the three confounded sibling factors in controlled SD 1.5 LoRA continuation:
  Factor 1: Initialization (Same Z vs. Different Z')
  Factor 2: Training Data  (Same pools A,B,C vs. Disjoint pools A',B',C')
  Factor 3: Random Stream  (Shared sampling/noise/timestep RNG in stages 2-3 vs. Independent RNG)

Runs 6 balanced full-color RGB families (2 flowers, 2 pets, 2 vehicles) with
Stage 1 = 100 steps, Stage 2 = 100 steps, Stage 3 = 400 steps (checkpoints at 100 and 400).
Scores every sibling cell with Layer Cosine, Output Subspace, Input Subspace,
Bilateral Subspace, and DC-Sub (lambda=1.0, 1.5) + Directionality.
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
    return torch.stack(tensors)  # (20, 3, H, W)


def encode_pools(families: list[str], donor_families: list[str], size: int = 256):
    """Encode all RGB image pools to FP16 VAE latents and CLIP text embeddings, then free VAE/CLIP."""
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to("cuda")
    vae.eval()
    tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    text_enc = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16).to("cuda")
    text_enc.eval()

    text_cache = {}
    with torch.inference_mode():
        for code, prompt in DOMAIN_PROMPTS.items():
            ids = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length,
                            truncation=True, return_tensors="pt").input_ids.to("cuda")
            text_cache[code] = text_enc(ids)[0].half().cpu()

        latent_cache = {}
        all_fams = sorted(set(families) | set(donor_families))
        for fam in all_fams:
            for pool in ("A", "B", "C"):
                x = load_rgb_tensors(IMG_ROOT / fam / pool, size=size)
                lats = []
                for i in range(0, len(x), 4):
                    batch = x[i:i+4].to("cuda", dtype=torch.float16)
                    dist = vae.encode(batch).latent_dist
                    # Deterministic mean scaling for clean fast caching
                    lats.append((dist.mean * vae.config.scaling_factor).half().cpu())
                latent_cache[(fam, pool)] = torch.cat(lats, dim=0)  # (20, 4, H/8, W/8)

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
            t = torch.empty(v.shape, dtype=torch.float32).uniform_(-bound, bound, generator=g)
            state[k] = t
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


def decomp_state(state: dict, k_sub: int = 6):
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
        "dc_sub_1.5": bi + 1.5 * max(0.0, asym),
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # 6 balanced families (2 flowers, 2 pets, 2 vehicles) + 6 disjoint donor families from same domain
    families = ["R46-F05", "R46-F06", "R46-P05", "R46-P06", "R46-V05", "R46-V06"]
    donors = ["R46-F07", "R46-F08", "R46-P07", "R46-P08", "R46-V07", "R46-V08"]
    S1, S2, S3 = 80, 80, 320  # Stage 3 saves at 80 and 320

    print("=== GPU Experiment A: 2x2x2 Factorial Sibling Ablation (6 RGB families) ===", flush=True)
    t_all = time.perf_counter()
    lat_cache, txt_cache = encode_pools(families, donors, size=256)
    print(f"Encoded RGB latents in {time.perf_counter() - t_all:.1f}s", flush=True)

    unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", variant="fp16", torch_dtype=torch.float16).to("cuda")
    unet.requires_grad_(False)
    cfg = LoraConfig(r=8, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], lora_dropout=0.0, bias="none")
    unet = get_peft_model(unet, cfg)
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    scheduler = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")

    rows = []
    for f_idx, (fam, donor) in enumerate(zip(families, donors)):
        t_f = time.perf_counter()
        dom = fam.split("-")[1][0]  # F, P, or V
        txt = txt_cache[dom].to("cuda")
        lat_same = {p: lat_cache[(fam, p)].to("cuda") for p in ("A", "B", "C")}
        lat_diff = {p: lat_cache[(donor, p)].to("cuda") for p in ("A", "B", "C")}

        base_seed = 900_000 + f_idx * 1000
        Z = make_init_state(unet, base_seed + 1)
        Z2 = make_init_state(unet, base_seed + 2)

        # True chain: Z -> P (80) -> C (80) -> D (80, 320)
        P_st = train_segment(unet, scheduler, Z, lat_same["A"], txt, S1, base_seed + 101)[S1]
        C_st = train_segment(unet, scheduler, P_st, lat_same["B"], txt, S2, base_seed + 103)[S2]
        D_ckpts = train_segment(unet, scheduler, C_st, lat_same["C"], txt, S3, base_seed + 104, save_steps=(S1,))

        dp_P = decomp_state(P_st)
        dp_C = decomp_state(C_st)
        dq_100 = decomp_state(D_ckpts[S1])
        dq_400 = decomp_state(D_ckpts[S3])

        for q_step, dq in ((S1, dq_100), (S3, dq_400)):
            for role, dp in (("P", dp_P), ("C", dp_C)):
                sc = score_pair(dq, dp)
                rows.append({"family": fam, "domain": dom, "D_step": q_step, "cell": f"TRUE_{role}",
                             "same_init": -1, "same_data": -1, "shared_stream": -1, "cand_step": S1, **sc})

        # 4 Stage-1 roots: (same_init in {1,0}) x (same_data in {1,0}), independent stage-1 stream from P
        roots = {}
        for same_init in (1, 0):
            for same_data in (1, 0):
                init_w = Z if same_init else Z2
                pool_a = lat_same["A"] if same_data else lat_diff["A"]
                s1_seed = base_seed + 200 + same_init * 2 + same_data
                roots[(same_init, same_data)] = train_segment(unet, scheduler, init_w, pool_a, txt, S1, s1_seed)[S1]

        # 8 Stage-2+3 factorial cells: (same_init) x (same_data) x (shared_stream)
        for same_init in (1, 0):
            for same_data in (1, 0):
                pool_b = lat_same["B"] if same_data else lat_diff["B"]
                pool_c = lat_same["C"] if same_data else lat_diff["C"]
                for shared_stream in (1, 0):
                    s2_seed = (base_seed + 103) if shared_stream else (base_seed + 300 + same_init * 4 + same_data * 2)
                    s3_seed = (base_seed + 104) if shared_stream else (base_seed + 400 + same_init * 4 + same_data * 2)
                    s2_st = train_segment(unet, scheduler, roots[(same_init, same_data)], pool_b, txt, S2, s2_seed)[S2]
                    s3_ckpts = train_segment(unet, scheduler, s2_st, pool_c, txt, S3, s3_seed, save_steps=(S1,))
                    dp_100 = decomp_state(s3_ckpts[S1])
                    dp_400 = decomp_state(s3_ckpts[S3])
                    cell_name = f"I{same_init}_D{same_data}_S{shared_stream}"
                    for q_step, dq in ((S1, dq_100), (S3, dq_400)):
                        for c_step, dp in ((S1, dp_100), (S3, dp_400)):
                            sc = score_pair(dq, dp)
                            rows.append({
                                "family": fam, "domain": dom, "D_step": q_step, "cell": cell_name,
                                "same_init": same_init, "same_data": same_data, "shared_stream": shared_stream,
                                "cand_step": c_step, **sc,
                            })
        print(f"  Finished family {f_idx+1}/{len(families)} ({fam}) in {time.perf_counter()-t_f:.1f}s", flush=True)

    # Save raw CSV
    csv_path = OUT_DIR / "factorial_2x2x2_raw.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Summarize all 8 factorial cells at D_step=100 and D_step=400!
    summary = {}
    metrics = ["layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dc_sub_1.0", "dc_sub_1.5"]
    for q_step in (S1, S3):
        summary[str(q_step)] = {}
        print(f"\n=== 2x2x2 Factorial Summary at D_step={q_step} (6 RGB families) ===")
        for same_init in (1, 0):
            for same_data in (1, 0):
                for shared_stream in (1, 0):
                    cell = f"I{same_init}_D{same_data}_S{shared_stream}"
                    cell_res = {}
                    for m in metrics:
                        p_vals, bg_vals = [], []
                        for fam in families:
                            p_sc = next(r[m] for r in rows if r["family"] == fam and r["D_step"] == q_step and r["cell"] == "TRUE_P")
                            bg_sc = max(r[m] for r in rows if r["family"] == fam and r["D_step"] == q_step and r["cell"] == cell)
                            p_vals.append(p_sc)
                            bg_vals.append(bg_sc)
                        p_arr, bg_arr = np.array(p_vals), np.array(bg_vals)
                        cell_res[m] = {
                            "P_med": float(np.median(p_arr)),
                            "bg_max_med": float(np.median(bg_arr)),
                            "margin_med": float(np.median(p_arr - bg_arr)),
                            "top1": int(np.sum(p_arr > bg_arr)),
                        }
                    summary[str(q_step)][cell] = cell_res
                    print(f"  {cell} (Init={same_init},Data={same_data},Stream={shared_stream}) | "
                          f"Cos: bg={cell_res['layer_cosine']['bg_max_med']:.3f} T1={cell_res['layer_cosine']['top1']}/6 | "
                          f"OutSub: bg={cell_res['output_subspace']['bg_max_med']:.3f} T1={cell_res['output_subspace']['top1']}/6 | "
                          f"BiSub: bg={cell_res['bilateral_subspace']['bg_max_med']:.3f} T1={cell_res['bilateral_subspace']['top1']}/6 | "
                          f"DC1.0: bg={cell_res['dc_sub_1.0']['bg_max_med']:.3f} T1={cell_res['dc_sub_1.0']['top1']}/6")

    (OUT_DIR / "factorial_2x2x2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE 2x2x2 Factorial in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

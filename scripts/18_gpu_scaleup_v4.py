"""Protocol v4 Weekend Scale-Up GPU Suite (Crash-Proof & Automatically Resumable).

Scales up all three smaller GPU stress/ablation suites while preserving existing
pre-registered v1/v2 artifacts untouched:
  1. LR-Sens      : n=3  -> n=15 balanced RGB families (5/domain; 12 new families x 3 LRs)
  2. RGB512-Long  : n=6  -> n=15 balanced 512px Rank-16 families (5/domain; 9 new families, up to 1,200 steps)
  3. Fac-2x2x2    : n=6  -> n=12 balanced 2x2x2 factorial families (4/domain; 6 new families + 6 disjoint donors)

Design guarantees:
  - Seeds from original raw CSVs (preserving prior families bit-for-bit).
  - Flushes raw CSV + recomputes summary JSON with exact Clopper-Pearson 95% CIs
    after EVERY completed family, so interrupting or rebooting loses at most 1 family.
  - Non-overlapping family splits (never touches HardSib-60 CAL families F01..04, P01..04, V01..04).

Usage:
  & "D:\\LoRA-hash_实验数据\\03_训练与模型\\SD15_独立推理环境\\Scripts\\python.exe" scripts/18_gpu_scaleup_v4.py --suite all
  & "D:\\LoRA-hash_实验数据\\03_训练与模型\\SD15_独立推理环境\\Scripts\\python.exe" scripts/18_gpu_scaleup_v4.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import time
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

# Exact family assignments (100% disjoint from CAL F01..04 / P01..04 / V01..04)
LR_FAMILIES = [
    # Existing 3 from protocol v2 (f_idx 0..2)
    "R46-F05", "R46-P05", "R46-V05",
    # 12 new balanced families (f_idx 3..14)
    "R46-F11", "R46-P11", "R46-V11",
    "R46-F12", "R46-P12", "R46-V12",
    "R46-F13", "R46-P13", "R46-V13",
    "R46-F14", "R46-P14", "R46-V14",
]

RGB512_FAMILIES = [
    # Existing 6 from v1 (f_idx 0..5)
    "R46-F09", "R46-F10", "R46-P09", "R46-P10", "R46-V09", "R46-V10",
    # 9 new balanced families (f_idx 6..14)
    "R46-F15", "R46-P15", "R46-V15",
    "R46-F16", "R46-P16", "R46-V16",
    "R46-F17", "R46-P17", "R46-V17",
]

FAC_FAMILIES = [
    # Existing 6 from v1 (f_idx 0..5)
    "R46-F05", "R46-F06", "R46-P05", "R46-P06", "R46-V05", "R46-V06",
    # 6 new balanced families (f_idx 6..11)
    "R46-F18", "R46-F19", "R46-P18", "R46-P19", "R46-V18", "R46-V19",
]
FAC_DONORS = [
    # Existing 6 donors from v1
    "R46-F07", "R46-F08", "R46-P07", "R46-P08", "R46-V07", "R46-V08",
    # 6 strictly disjoint new donors
    "R46-F20", "R46-F21", "R46-P20", "R46-P21", "R46-V20", "R46-V21",
]

PROMPTS_256 = {
    "F": "a photograph of a flower",
    "P": "a photograph of a pet",
    "V": "a photograph of a vehicle",
}
PROMPTS_512 = {
    "F": "a high-resolution color photograph of a flower",
    "P": "a high-resolution color photograph of a pet",
    "V": "a high-resolution color photograph of a vehicle",
}


def clopper_pearson_ci95(k: int, n: int) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def load_rgb_tensors(pool_dir: Path, size: int) -> torch.Tensor:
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
        left = (nw - size) // 2
        top = (nh - size) // 2
        im = im.crop((left, top, left + size, top + size))
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors)


def encode_pools(families: list[str], size: int, prompts: dict[str, str], batch_size: int = 4):
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to("cuda")
    vae.eval()
    tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    text_enc = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16).to("cuda")
    text_enc.eval()
    text_cache, latent_cache = {}, {}
    with torch.inference_mode():
        for code, prompt in prompts.items():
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


def build_lora_unet(rank: int):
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


def decomp_state(state: dict, k_sub: int):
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


def score_pair(dq, dp, k_sub: int, include_dc15: bool = False):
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
    res = {
        "layer_cosine": s_cos / n_mod,
        "output_subspace": so,
        "input_subspace": si,
        "bilateral_subspace": bi,
        "dir_energy_asym": asym,
        "dc_sub_1.0": bi + 1.0 * max(0.0, asym),
    }
    if include_dc15:
        res["dc_sub_1.5"] = bi + 1.5 * max(0.0, asym)
    return res


def load_or_seed_rows(target_csv: Path, seed_csv: Path, numeric_ints: set[str], numeric_floats: set[str]):
    src = target_csv if target_csv.exists() else seed_csv
    rows = []
    if src.exists():
        with src.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                row = dict(r)
                for k in numeric_ints:
                    if k in row:
                        row[k] = int(row[k])
                for k in numeric_floats:
                    if k in row:
                        row[k] = float(row[k])
                rows.append(row)
    return rows


def save_csv_atomic(path: Path, rows: list[dict]):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


# ==============================================================================
# Suite 1: LR-Sens (n=3 -> n=15)
# ==============================================================================
def summarize_lr(rows: list[dict], done_fams: list[str], out_json: Path):
    lrs = [5e-5, 1e-4, 3e-4]
    q_steps = (60, 120, 240, 360, 480, 600)
    n_f = len(done_fams)
    summary = {"n_families": n_f, "families": done_fams, "lrs": {}}
    for lr in lrs:
        lr_s = f"{lr:.0e}"
        d_lr = {"steps": {}}
        for st in q_steps:
            st_d = {}
            for m in ("layer_cosine", "output_subspace", "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0"):
                pv = [next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "P") for f in done_fams]
                ind = [max(next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "Iind_120"),
                           next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "Iind_600")) for f in done_fams]
                jv = [max(next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "J_120"),
                          next(r[m] for r in rows if r["family"] == f and r["lr"] == lr_s and r["D_step"] == st and r["role"] == "J_600")) for f in done_fams]
                margins = [p - b for p, b in zip(pv, ind)]
                t1_ind = sum(1 for p, b in zip(pv, ind) if p > b)
                st_d[m] = {
                    "P_med": float(np.median(pv)), "Iind_med": float(np.median(ind)), "J_med": float(np.median(jv)),
                    "margin_med": float(np.median(margins)),
                    "Top1_Iind": t1_ind, "Top1_Iind_ci95": clopper_pearson_ci95(t1_ind, n_f),
                    "failed_criterion": (t1_ind < n_f or float(np.median(margins)) <= 0.0),
                }
            d_lr["steps"][str(st)] = st_d
        bi_60 = d_lr["steps"]["60"]["bilateral_subspace"]["P_med"]
        bi_600 = d_lr["steps"]["600"]["bilateral_subspace"]["P_med"]
        dc_60 = d_lr["steps"]["60"]["dc_sub_1.0"]["P_med"]
        dc_600 = d_lr["steps"]["600"]["dc_sub_1.0"]["P_med"]
        bi_drift = bi_600 - bi_60
        dc_drift = dc_600 - dc_60
        dd_peak_step = max(q_steps, key=lambda s: d_lr["steps"][str(s)]["dir_energy_asym"]["P_med"])

        # LOFO reference threshold recall across n_f * 6 queries
        lofo_rec_dc = lofo_fpir_dc = lofo_rec_bi = lofo_fpir_bi = 0
        total_q = n_f * len(q_steps)
        if n_f >= 2:
            for held in done_fams:
                cal_f = [f for f in done_fams if f != held]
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
        d_lr["aggregate"] = {
            "bi_drift_60_to_600": bi_drift,
            "dc_drift_60_to_600": dc_drift,
            "drift_reduction_pct": (1.0 - abs(dc_drift) / max(abs(bi_drift), 1e-9)) * 100.0,
            "delta_dir_peak_step": dd_peak_step,
            "delta_dir_peak_val": d_lr["steps"][str(dd_peak_step)]["dir_energy_asym"]["P_med"],
            "lofo_total_queries": total_q,
            "lofo_ref_dc_rec": lofo_rec_dc, "lofo_ref_dc_fpir": lofo_fpir_dc,
            "lofo_ref_bi_rec": lofo_rec_bi, "lofo_ref_bi_fpir": lofo_fpir_bi,
            "any_step_failed_dc": any(d_lr["steps"][str(s)]["dc_sub_1.0"]["failed_criterion"] for s in q_steps),
        }
        summary["lrs"][lr_s] = d_lr
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_lr_scaleup():
    raw_csv = OUT_DIR / "v4_gpu_lr_sensitivity_n15_raw.csv"
    seed_csv = OUT_DIR / "v2_gpu_lr_sensitivity_raw.csv"
    out_json = OUT_DIR / "v4_gpu_lr_sensitivity_n15.json"
    num_floats = {"layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0"}
    rows = load_or_seed_rows(raw_csv, seed_csv, {"D_step"}, num_floats)
    done_set = {r["family"] for r in rows}
    todo = [(idx, f) for idx, f in enumerate(LR_FAMILIES) if f not in done_set]
    print(f"\n=== [Suite 1/3] LR-Sens Scale-Up: {len(done_set)}/{len(LR_FAMILIES)} done, {len(todo)} remaining ===", flush=True)
    if not todo:
        done_fams = [f for f in LR_FAMILIES if f in done_set]
        summarize_lr(rows, done_fams, out_json)
        return

    lrs = [5e-5, 1e-4, 3e-4]
    q_steps = (60, 120, 240, 360, 480, 600)
    lat_cache, txt_cache = encode_pools([f for _, f in todo], size=256, prompts=PROMPTS_256, batch_size=4)
    unet, scheduler = build_lora_unet(rank=8)

    for f_idx, fam in todo:
        t0 = time.perf_counter()
        dom = fam.split("-")[1][0]
        txt = txt_cache[dom].to("cuda")
        lats = {p: lat_cache[(fam, p)].to("cuda") for p in ("A", "B", "C")}
        bseed = 980_000 + f_idx * 1000
        Z = make_init_state(unet, bseed + 1)
        Z2 = make_init_state(unet, bseed + 2)

        P_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, bseed + 101, lr=1e-4)[120]
        I0_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, bseed + 102, lr=1e-4)[120]
        J0_st = train_segment(unet, scheduler, Z2, lats["A"], txt, 120, bseed + 103, lr=1e-4)[120]
        dp_P = decomp_state(P_st, k_sub=6)

        fam_rows = []
        for lr_idx, lr in enumerate(lrs):
            s_off = lr_idx * 20
            C_st = train_segment(unet, scheduler, P_st, lats["B"], txt, 120, bseed + 201 + s_off, lr=lr)[120]
            D_ck = train_segment(unet, scheduler, C_st, lats["C"], txt, 600, bseed + 202 + s_off, lr=lr, save_steps=(60, 120, 240, 360, 480))
            I2_st = train_segment(unet, scheduler, I0_st, lats["B"], txt, 120, bseed + 301 + s_off, lr=lr)[120]
            I3_ck = train_segment(unet, scheduler, I2_st, lats["C"], txt, 600, bseed + 302 + s_off, lr=lr, save_steps=(120,))
            J2_st = train_segment(unet, scheduler, J0_st, lats["B"], txt, 120, bseed + 401 + s_off, lr=lr)[120]
            J3_ck = train_segment(unet, scheduler, J2_st, lats["C"], txt, 600, bseed + 402 + s_off, lr=lr, save_steps=(120,))

            cands = {
                "P": dp_P,
                "C": decomp_state(C_st, k_sub=6),
                "Iind_120": decomp_state(I3_ck[120], k_sub=6),
                "Iind_600": decomp_state(I3_ck[600], k_sub=6),
                "J_120": decomp_state(J3_ck[120], k_sub=6),
                "J_600": decomp_state(J3_ck[600], k_sub=6),
            }
            for st in q_steps:
                dq = decomp_state(D_ck[st], k_sub=6)
                for role, dp in cands.items():
                    sc = score_pair(dq, dp, k_sub=6, include_dc15=False)
                    fam_rows.append({"family": fam, "domain": dom, "lr": f"{lr:.0e}", "D_step": st, "role": role, **sc})

        rows.extend(fam_rows)
        done_set.add(fam)
        save_csv_atomic(raw_csv, rows)
        done_fams = [f for f in LR_FAMILIES if f in done_set]
        summ = summarize_lr(rows, done_fams, out_json)
        dt = time.perf_counter() - t0
        ag1 = summ["lrs"]["1e-04"]["aggregate"]
        print(f"  [LR {len(done_fams):2d}/{len(LR_FAMILIES)}] {fam} saved in {dt:.1f}s | 1e-4 drift_red={ag1['drift_reduction_pct']:.1f}% LOFO={ag1['lofo_ref_dc_rec']}/{ag1['lofo_total_queries']} (FP={ag1['lofo_ref_dc_fpir']})", flush=True)

    del unet, scheduler, lat_cache, txt_cache
    gc.collect()
    torch.cuda.empty_cache()


# ==============================================================================
# Suite 2: RGB512-Long (n=6 -> n=15, Rank-16, 1,200 steps)
# ==============================================================================
def summarize_rgb512(rows: list[dict], done_fams: list[str], out_json: Path):
    q_steps = (120, 300, 600, 900, 1200)
    n_f = len(done_fams)
    summary = {"n_families": n_f, "families": done_fams, "metrics": {}}
    for m in ("layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0", "dc_sub_1.5"):
        summary["metrics"][m] = {}
        for st in q_steps:
            p_v = np.array([next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "P") for f in done_fams])
            c_v = np.array([next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "C") for f in done_fams])
            ind_v = np.array([max(next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "Iind_120"),
                                  next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "Iind_600")) for f in done_fams])
            j_v = np.array([max(next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "J_120"),
                                next(r[m] for r in rows if r["family"] == f and r["D_step"] == st and r["role"] == "J_600")) for f in done_fams])
            t1_ind = int(np.sum(p_v > ind_v))
            t1_j = int(np.sum(p_v > j_v))
            dir_pos = int(np.sum(p_v > 0))
            summary["metrics"][m][str(st)] = {
                "P_med": float(np.median(p_v)), "P_min": float(np.min(p_v)),
                "C_med": float(np.median(c_v)),
                "Iind_med": float(np.median(ind_v)), "Iind_max": float(np.max(ind_v)),
                "J_med": float(np.median(j_v)),
                "margin_med": float(np.median(p_v - ind_v)),
                "Top1_Iind": t1_ind, "Top1_Iind_ci95": clopper_pearson_ci95(t1_ind, n_f),
                "Top1_J": t1_j, "Dir_pos_P": dir_pos,
            }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_rgb512_scaleup():
    raw_csv = OUT_DIR / "v4_rgb512_rank16_long_n15_raw.csv"
    seed_csv = OUT_DIR / "rgb512_rank16_long_raw.csv"
    out_json = OUT_DIR / "v4_rgb512_rank16_long_n15_summary.json"
    num_floats = {"layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0", "dc_sub_1.5"}
    rows = load_or_seed_rows(raw_csv, seed_csv, {"D_step"}, num_floats)
    done_set = {r["family"] for r in rows}
    todo = [(idx, f) for idx, f in enumerate(RGB512_FAMILIES) if f not in done_set]
    print(f"\n=== [Suite 2/3] RGB512-Long Scale-Up: {len(done_set)}/{len(RGB512_FAMILIES)} done, {len(todo)} remaining ===", flush=True)
    if not todo:
        done_fams = [f for f in RGB512_FAMILIES if f in done_set]
        summarize_rgb512(rows, done_fams, out_json)
        return

    q_steps = (120, 300, 600, 900, 1200)
    lat_cache, txt_cache = encode_pools([f for _, f in todo], size=512, prompts=PROMPTS_512, batch_size=2)
    unet, scheduler = build_lora_unet(rank=16)

    for f_idx, fam in todo:
        t0 = time.perf_counter()
        dom = fam.split("-")[1][0]
        txt = txt_cache[dom].to("cuda")
        lats = {p: lat_cache[(fam, p)].to("cuda") for p in ("A", "B", "C")}
        base_seed = 950_000 + f_idx * 1000
        Z = make_init_state(unet, base_seed + 1)
        Z2 = make_init_state(unet, base_seed + 2)

        P_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, base_seed + 101, lr=1e-4)[120]
        C_st = train_segment(unet, scheduler, P_st, lats["B"], txt, 120, base_seed + 103, lr=1e-4)[120]
        D_ckpts = train_segment(unet, scheduler, C_st, lats["C"], txt, 1200, base_seed + 104, lr=1e-4, save_steps=(120, 300, 600, 900))

        I0_st = train_segment(unet, scheduler, Z, lats["A"], txt, 120, base_seed + 201, lr=1e-4)[120]
        I2_st = train_segment(unet, scheduler, I0_st, lats["B"], txt, 120, base_seed + 203, lr=1e-4)[120]
        I3_ckpts = train_segment(unet, scheduler, I2_st, lats["C"], txt, 600, base_seed + 204, lr=1e-4, save_steps=(120,))

        J0_st = train_segment(unet, scheduler, Z2, lats["A"], txt, 120, base_seed + 301, lr=1e-4)[120]
        J2_st = train_segment(unet, scheduler, J0_st, lats["B"], txt, 120, base_seed + 303, lr=1e-4)[120]
        J3_ckpts = train_segment(unet, scheduler, J2_st, lats["C"], txt, 600, base_seed + 304, lr=1e-4, save_steps=(120,))

        cands = {
            "P": decomp_state(P_st, k_sub=12),
            "C": decomp_state(C_st, k_sub=12),
            "Iind_120": decomp_state(I3_ckpts[120], k_sub=12),
            "Iind_600": decomp_state(I3_ckpts[600], k_sub=12),
            "J_120": decomp_state(J3_ckpts[120], k_sub=12),
            "J_600": decomp_state(J3_ckpts[600], k_sub=12),
        }
        fam_rows = []
        for st in q_steps:
            dq = decomp_state(D_ckpts[st], k_sub=12)
            for role, dp in cands.items():
                sc = score_pair(dq, dp, k_sub=12, include_dc15=True)
                fam_rows.append({"family": fam, "domain": dom, "D_step": st, "role": role, **sc})

        rows.extend(fam_rows)
        done_set.add(fam)
        save_csv_atomic(raw_csv, rows)
        done_fams = [f for f in RGB512_FAMILIES if f in done_set]
        summ = summarize_rgb512(rows, done_fams, out_json)
        dt = time.perf_counter() - t0
        s1200_dc = summ["metrics"]["dc_sub_1.0"]["1200"]
        s1200_bi = summ["metrics"]["bilateral_subspace"]["1200"]
        print(f"  [RGB512 {len(done_fams):2d}/{len(RGB512_FAMILIES)}] {fam} saved in {dt:.1f}s | step1200 Top1: Bi={s1200_bi['Top1_Iind']}/{len(done_fams)}, DC1.0={s1200_dc['Top1_Iind']}/{len(done_fams)} (margin={s1200_dc['margin_med']:+.4f})", flush=True)

    del unet, scheduler, lat_cache, txt_cache
    gc.collect()
    torch.cuda.empty_cache()


# ==============================================================================
# Suite 3: Fac-2x2x2 (n=6 -> n=12, 8 factorial cells)
# ==============================================================================
def summarize_fac(rows: list[dict], done_fams: list[str], out_json: Path):
    S1, S3 = 80, 320
    n_f = len(done_fams)
    metrics = ["layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dc_sub_1.0", "dc_sub_1.5"]
    summary = {"n_families": n_f, "families": done_fams, "steps": {}}
    for q_step in (S1, S3):
        summary["steps"][str(q_step)] = {}
        for same_init in (1, 0):
            for same_data in (1, 0):
                for shared_stream in (1, 0):
                    cell = f"I{same_init}_D{same_data}_S{shared_stream}"
                    cell_res = {}
                    for m in metrics:
                        p_vals, bg_vals = [], []
                        for fam in done_fams:
                            p_sc = next(r[m] for r in rows if r["family"] == fam and r["D_step"] == q_step and r["cell"] == "TRUE_P")
                            bg_sc = max(r[m] for r in rows if r["family"] == fam and r["D_step"] == q_step and r["cell"] == cell)
                            p_vals.append(p_sc)
                            bg_vals.append(bg_sc)
                        p_arr, bg_arr = np.array(p_vals), np.array(bg_vals)
                        t1 = int(np.sum(p_arr > bg_arr))
                        cell_res[m] = {
                            "P_med": float(np.median(p_arr)),
                            "bg_max_med": float(np.median(bg_arr)),
                            "margin_med": float(np.median(p_arr - bg_arr)),
                            "top1": t1,
                            "top1_ci95": clopper_pearson_ci95(t1, n_f),
                        }
                    summary["steps"][str(q_step)][cell] = cell_res
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_fac_scaleup():
    raw_csv = OUT_DIR / "v4_factorial_2x2x2_n12_raw.csv"
    seed_csv = OUT_DIR / "factorial_2x2x2_raw.csv"
    out_json = OUT_DIR / "v4_factorial_2x2x2_n12_summary.json"
    num_ints = {"D_step", "same_init", "same_data", "shared_stream", "cand_step"}
    num_floats = {"layer_cosine", "output_subspace", "input_subspace", "bilateral_subspace", "dir_energy_asym", "dc_sub_1.0", "dc_sub_1.5"}
    rows = load_or_seed_rows(raw_csv, seed_csv, num_ints, num_floats)
    done_set = {r["family"] for r in rows}
    todo = [(idx, f, d) for idx, (f, d) in enumerate(zip(FAC_FAMILIES, FAC_DONORS)) if f not in done_set]
    print(f"\n=== [Suite 3/3] Fac-2x2x2 Scale-Up: {len(done_set)}/{len(FAC_FAMILIES)} done, {len(todo)} remaining ===", flush=True)
    if not todo:
        done_fams = [f for f in FAC_FAMILIES if f in done_set]
        summarize_fac(rows, done_fams, out_json)
        return

    S1, S2, S3 = 80, 80, 320
    all_needed = sorted({f for _, f, _ in todo} | {d for _, _, d in todo})
    lat_cache, txt_cache = encode_pools(all_needed, size=256, prompts=PROMPTS_256, batch_size=4)
    unet, scheduler = build_lora_unet(rank=8)

    for f_idx, fam, donor in todo:
        t0 = time.perf_counter()
        dom = fam.split("-")[1][0]
        txt = txt_cache[dom].to("cuda")
        lat_same = {p: lat_cache[(fam, p)].to("cuda") for p in ("A", "B", "C")}
        lat_diff = {p: lat_cache[(donor, p)].to("cuda") for p in ("A", "B", "C")}

        base_seed = 900_000 + f_idx * 1000
        Z = make_init_state(unet, base_seed + 1)
        Z2 = make_init_state(unet, base_seed + 2)

        P_st = train_segment(unet, scheduler, Z, lat_same["A"], txt, S1, base_seed + 101, lr=1e-4)[S1]
        C_st = train_segment(unet, scheduler, P_st, lat_same["B"], txt, S2, base_seed + 103, lr=1e-4)[S2]
        D_ckpts = train_segment(unet, scheduler, C_st, lat_same["C"], txt, S3, base_seed + 104, lr=1e-4, save_steps=(S1,))

        dp_P = decomp_state(P_st, k_sub=6)
        dp_C = decomp_state(C_st, k_sub=6)
        dq_100 = decomp_state(D_ckpts[S1], k_sub=6)
        dq_400 = decomp_state(D_ckpts[S3], k_sub=6)

        fam_rows = []
        for q_step, dq in ((S1, dq_100), (S3, dq_400)):
            for role, dp in (("P", dp_P), ("C", dp_C)):
                sc = score_pair(dq, dp, k_sub=6, include_dc15=True)
                fam_rows.append({"family": fam, "domain": dom, "D_step": q_step, "cell": f"TRUE_{role}",
                                 "same_init": -1, "same_data": -1, "shared_stream": -1, "cand_step": S1, **sc})

        roots = {}
        for same_init in (1, 0):
            for same_data in (1, 0):
                init_w = Z if same_init else Z2
                pool_a = lat_same["A"] if same_data else lat_diff["A"]
                s1_seed = base_seed + 200 + same_init * 2 + same_data
                roots[(same_init, same_data)] = train_segment(unet, scheduler, init_w, pool_a, txt, S1, s1_seed, lr=1e-4)[S1]

        for same_init in (1, 0):
            for same_data in (1, 0):
                pool_b = lat_same["B"] if same_data else lat_diff["B"]
                pool_c = lat_same["C"] if same_data else lat_diff["C"]
                for shared_stream in (1, 0):
                    s2_seed = (base_seed + 103) if shared_stream else (base_seed + 300 + same_init * 4 + same_data * 2)
                    s3_seed = (base_seed + 104) if shared_stream else (base_seed + 400 + same_init * 4 + same_data * 2)
                    s2_st = train_segment(unet, scheduler, roots[(same_init, same_data)], pool_b, txt, S2, s2_seed, lr=1e-4)[S2]
                    s3_ckpts = train_segment(unet, scheduler, s2_st, pool_c, txt, S3, s3_seed, lr=1e-4, save_steps=(S1,))
                    dp_100 = decomp_state(s3_ckpts[S1], k_sub=6)
                    dp_400 = decomp_state(s3_ckpts[S3], k_sub=6)
                    cell_name = f"I{same_init}_D{same_data}_S{shared_stream}"
                    for q_step, dq in ((S1, dq_100), (S3, dq_400)):
                        for c_step, dp in ((S1, dp_100), (S3, dp_400)):
                            sc = score_pair(dq, dp, k_sub=6, include_dc15=True)
                            fam_rows.append({
                                "family": fam, "domain": dom, "D_step": q_step, "cell": cell_name,
                                "same_init": same_init, "same_data": same_data, "shared_stream": shared_stream,
                                "cand_step": c_step, **sc,
                            })

        rows.extend(fam_rows)
        done_set.add(fam)
        save_csv_atomic(raw_csv, rows)
        done_fams = [f for f in FAC_FAMILIES if f in done_set]
        summ = summarize_fac(rows, done_fams, out_json)
        dt = time.perf_counter() - t0
        c111 = summ["steps"]["320"]["I1_D1_S1"]
        print(f"  [Fac {len(done_fams):2d}/{len(FAC_FAMILIES)}] {fam} (donor={donor}) saved in {dt:.1f}s | I1D1S1@320 Top1: Bi={c111['bilateral_subspace']['top1']}/{len(done_fams)}, DC1.0={c111['dc_sub_1.0']['top1']}/{len(done_fams)}", flush=True)

    del unet, scheduler, lat_cache, txt_cache
    gc.collect()
    torch.cuda.empty_cache()


def run_dry_check():
    print("=== Dry-Run Path & Data Integrity Check ===")
    assert Path(BASE).exists(), f"Missing BASE model: {BASE}"
    all_fams = sorted(set(LR_FAMILIES) | set(RGB512_FAMILIES) | set(FAC_FAMILIES) | set(FAC_DONORS))
    for fam in all_fams:
        for pool in ("A", "B", "C"):
            p = IMG_ROOT / fam / pool
            cnt = len(list(p.glob("*.jpg"))) + len(list(p.glob("*.png")))
            assert cnt >= 20, f"Pool {p} has only {cnt} images (<20)"
    # Verify zero overlap with HardSib-60 CAL families (01..04)
    cal = {f"R46-{d}0{i}" for d in ("F", "P", "V") for i in (1, 2, 3, 4)}
    assert not (set(all_fams) & cal), f"Overlap with CAL: {set(all_fams) & cal}"
    assert not (set(FAC_FAMILIES) & set(FAC_DONORS)), "Fac families/donors overlap!"
    print(f"OK: CUDA={torch.cuda.is_available()} ({torch.cuda.get_device_name(0)}), "
          f"verified {len(all_fams)} families x 3 pools (>=20 imgs each), 0 CAL overlap!")


def main():
    parser = argparse.ArgumentParser(description="Protocol v4 Weekend Scale-Up GPU Suite")
    parser.add_argument("--suite", choices=["all", "lr", "rgb512", "fac"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_check()
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    t_all = time.perf_counter()
    if args.suite in ("all", "lr"):
        run_lr_scaleup()
    if args.suite in ("all", "rgb512"):
        run_rgb512_scaleup()
    if args.suite in ("all", "fac"):
        run_fac_scaleup()
    print(f"\n=== ALL REQUESTED v4 SCALE-UP SUITES COMPLETED in {(time.perf_counter()-t_all)/60:.1f} min! ===", flush=True)


if __name__ == "__main__":
    main()

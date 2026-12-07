# DC-Sub: Drift-Compensated Asymmetric Subspace Screening for Continued LoRA Provenance

Official code, protocol-frozen frozen evaluation protocol, and archived score tables accompanying the manuscript:

> **Ranking Outlives Thresholds: Drift-Compensated Asymmetric Subspace Screening for Continued LoRA Provenance**  
> Jia Fan<sup>a</sup>, Qilin Jing<sup>a,*</sup>, Haocheng Wang<sup>a</sup>, Chao Qi<sup>b</sup>  
> <sup>a</sup> School of Artificial Intelligence, Chengdu University of Information Technology, Chengdu 610225, China  
> <sup>b</sup> School of Computer and Software Engineering, Xihua University, Chengdu 610039, China  
> <sup>*</sup> Corresponding author: `3261903006@stu.cuit.edu.cn`

---

## Overview

Low-Rank Adaptation (LoRA) checkpoints are widely fine-tuned from published adapters and redistributed on open-weight hubs without verifiable lineage logs. Analyzing continued-training weight dynamics reveals two coupled failure modes:

1. **Long-horizon score drift (*ranking outlives thresholds*)**: true ancestors remain ranked ahead of independent adapters, yet decaying absolute similarity scores break static calibration thresholds under unknown continuation horizons.
2. **Symmetric-metric limitations**: symmetric overlaps struggle to separate closely related siblings or orient ancestor from descendant without third-party witness models.

**DC-Sub** is a training-free, inference-free, weight-only provenance metric that combines bilateral top-$k$ singular subspace overlap ($S_{\text{bi}}$) with a directional energy containment gap ($\Delta_{\text{dir}}$), naturally invariant to arbitrary invertible factor rewrites ($GL(r)$ gauge freedom) and adapter rescaling:

$$S_{\text{DC}}(q, p; \lambda) = S_{\text{bi}}(q, p) + \lambda \max\bigl(0,\; \Delta_{\text{dir}}(p \to q)\bigr)$$

paired with finite-sample **Split Conformal** threshold calibration across all four open-set gallery scenarios (CP-both, P-only, C-only, and sourceless abstention).

### Key Headline Findings
- **Cross-step drift reduction**: by **56%–67%** at standard learning rates ($\le 10^{-4}$; turning over under aggressive $\mathrm{lr}=3\times 10^{-4}$) (`results/dc_sub_validation.json`).
- **Hard-sibling ancestor recall**: lifts worst-case hard-sibling recall from **51/120** to **120/120** at **1/120 empirical FPIR** under a family-level Split Conformal bound of $\alpha = 7.7\%$ (`results/r46_r47_dc_sub_frozen.json`, `results/audit_conformal_stats.json`).
- **Witness-free directionality**: **88.8%–92.7%** ($P\to D$) and **73.8%–88.7%** ($C\to D$) ancestor-vs.-descendant orientation accuracy without base-model forward passes or witness checkpoints.
- **2×2×2 factorial confounder ablation** (`results/v4_factorial_2x2x2_n12_summary.json`, $n=12$ balanced RGB families, 96 sibling branches) disentangling shared initialization, training data, and RNG streams.
- **Scaled-up high-res & LR stress suites** (`results/v4_rgb512_rank16_long_n15_summary.json` and `results/v4_gpu_lr_sensitivity_n15.json`, $n=15$ balanced RGB families each; exact $95\%$ CI $[0.782, 1.000]$) frozen prior to execution in `protocol_v4_scaleup_frozen.json` (`18_gpu_scaleup_v4.py`, SHA-256 prefix `0eb37228`).
- **230 public Civitai continuation chains** (SD 1.5 & SDXL, `results/public_full_dc_sub.json`) plus wild community case studies (`results/civitai_real_cases.json`).

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify DC-Sub Core Implementation & Mathematical Invariances

Run the standalone self-test (verifies $GL(r)$ gauge invariance, scalar invariance, $\Delta_{\text{dir}}$ antisymmetry, and Split Conformal quantile calibration):

```bash
python dc_sub.py --self-test
```

Score any two `.safetensors` LoRA checkpoints directly (supports both PEFT `.lora_A/.lora_B` and Kohya `.lora_down/.lora_up` naming):

```bash
python dc_sub.py --candidate path/to/candidate_parent.safetensors --query path/to/query_child.safetensors
```

### 3. Reproduce Manuscript Metrics & All Figures from Archived Results

All raw score matrices and JSON summaries reported in the paper are archived in `results/` (1.23 MB total, no third-party weights required):

```bash
# Reproduce DC-Sub cross-step drift cancellation, R47, and R32 Split Conformal tables:
python scripts/05_validate_dc_sub.py

# Regenerate all publication figures (saved to figures/*.pdf and figures/*.png):
python scripts/11_generate_figures.py
```

---

## Cryptographic Verification of Pre-Registered Protocol (`protocol_v2_frozen.json`)

Before running the v2 confirmatory experiments (`14_cpu_baselines_and_gating.py`, `15_cpu_simhash_200gallery_recall.py`, `16_gpu_lr_sensitivity.py`), all scoring rules, directionality sign conventions, failure criteria, and script SHA-256 digests were cryptographically frozen in `protocol_v2_frozen.json`. These three scripts are preserved **byte-for-byte** in `scripts/` so reviewers can verify exact integrity:

```bash
python -c "import hashlib, json; p=json.load(open('protocol_v2_frozen.json')); print({k: hashlib.sha256(open('scripts/'+k,'rb').read()).hexdigest()==v for k,v in p['script_sha256'].items()})"
```

Expected output:

```text
{'14_cpu_baselines_and_gating.py': True, '15_cpu_simhash_200gallery_recall.py': True, '16_gpu_lr_sensitivity.py': True}
```

---

## Repository Structure

```text
DC-Sub-LoRA-Provenance/
├── dc_sub.py                      # Standalone gauge/scale-invariant DC-Sub + Split Conformal module & CLI
├── protocol_v2_frozen.json        # Protocol-frozen confirmatory protocol & script SHA-256 checksums
├── requirements.txt               # Python package requirements
├── LICENSE                        # MIT License
├── scripts/
│   ├── 01_explore_r47_rich_metrics.py        # Multi-step geometric score extraction (R47)
│   ├── 02_comprehensive_validation.py        # R44/R46 comprehensive validation & DET curves
│   ├── 03_cpu_robustness_and_civitai_cases.py# Pruning/noise/quantization/SVD robustness & wild Civitai cases
│   ├── 04_score_r32_hidden_steps.py          # R32 hidden random continuation-step benchmark (43-760 steps)
│   ├── 05_validate_dc_sub.py                 # DC-Sub drift cancellation & Split Conformal evaluation
│   ├── 06_r46_r47_dc_sub_frozen.py           # Frozen CAL->TEST transfer on R46 & R47 hard-sibling suites
│   ├── 07_two_stage_retrieval_benchmark.py   # Subspace-sketch + exact DC-Sub latency benchmark
│   ├── 08_gpu_factorial_2x2x2.py             # 2x2x2 (init x data x RNG) factorial ablation training & scoring
│   ├── 09_gpu_rgb512_rank16_long.py          # 512px rank-16 long-horizon (1200-step) stress suite
│   ├── 10_dc_sub_public_gallery.py           # Public SD1.5 gallery pilot evaluation
│   ├── 10b_dc_sub_full_public.py             # Full 230 public Civitai continuation chains (SD1.5 + SDXL)
│   ├── 11_generate_figures.py                # Reproduces all manuscript figures directly from results/
│   ├── 12_audit_conformal_and_stats.py       # Exact Clopper-Pearson CIs & family-level Split Conformal audit
│   ├── 14_cpu_baselines_and_gating.py        # [FROZEN SHA-256] Directionality baselines, Soft gating, 4-scenario tables
│   ├── 15_cpu_simhash_200gallery_recall.py   # [FROZEN SHA-256] 200-public-distractor SimHash Recall@K benchmark
│   ├── 16_gpu_lr_sensitivity.py              # [FROZEN SHA-256] Learning-rate sensitivity stress suite
│   ├── 17_cpu_v3_comprehensive_audit.py      # Full-table numerical verification audit
│   └── freeze_protocol_v2.py                 # Script used to generate protocol_v2_frozen.json
└── results/
    ├── r46_dc_sub_raw.csv, r47_rich_scores.csv, r32_hidden_steps_scores.csv
    ├── factorial_2x2x2_raw.csv, rgb512_rank16_long_raw.csv, v2_gpu_lr_sensitivity_raw.csv
    └── *.json                                # All verified summary, DET, robustness, conformal, and public-chain outputs
```

> **Note on Checkpoint Paths & Third-Party Weights:**  
> To respect third-party licenses and keep this repository lightweight, we do **not** redistribute public Civitai `.safetensors` weights or generated images. Scripts `01`–`04`, `06`–`10b`, `12`, and `14`–`17` retain their original experimental path constants (in particular `14`, `15`, and `16` are kept byte-for-byte intact to preserve their frozen SHA-256 hashes); update those directory constants when re-running against local checkpoints. All archived score matrices and JSON outputs are included in `results/` for immediate verification and figure regeneration.

---

## Citation

If you find this code or benchmark useful in your research, please cite:

```bibtex
@article{fan2026dcsub,
  title   = {Ranking Outlives Thresholds: Drift-Compensated Asymmetric Subspace Screening for Continued {LoRA} Provenance},
  author  = {Fan, Jia and Jing, Qilin and Wang, Haocheng and Qi, Chao},
  journal = {Neurocomputing (Under Review)},
  year    = {2026}
}
```

## Acknowledgements

This work was supported in part by the Key Program of the National Natural Science Foundation of China (Grant No. 62631024).

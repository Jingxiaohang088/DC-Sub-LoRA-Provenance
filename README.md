# DC-Sub: Asymmetric Subspace Screening for LoRA Provenance under Continued Fine-Tuning

Official code, protocol-frozen evaluation manifests, and archived score tables accompanying the manuscript:

> **Ranking Outlives Thresholds: Asymmetric Subspace Screening for LoRA Provenance under Continued Fine-Tuning**  
> Jia Fan<sup>a</sup>, Qilin Jing<sup>a,*</sup>, Haocheng Wang<sup>a</sup>, Chao Qi<sup>b</sup>  
> <sup>a</sup> School of Artificial Intelligence, Chengdu University of Information Technology, Chengdu 610225, China  
> <sup>b</sup> School of Computer and Software Engineering, Xihua University, Chengdu 610039, China  
> <sup>*</sup> Corresponding author: `3261903006@stu.cuit.edu.cn`

---

## Overview

Low-Rank Adaptation (LoRA) checkpoints are widely fine-tuned from published adapters and redistributed on open-weight hubs without verifiable lineage logs. Analyzing continued-training weight dynamics reveals two coupled failure modes:

1. **Long-horizon score drift (*ranking outlives thresholds*)**: true ancestors remain ranked ahead of independent adapters, yet decaying absolute similarity scores break static calibration thresholds under unknown continuation horizons.
2. **Symmetric-metric limitations**: symmetric overlaps struggle to separate closely related siblings (both shared-initialization and shared-trained-ancestor collateral branches) or orient ancestor from descendant without third-party witness models.

**DC-Sub** is a training-free, inference-free, weight-only provenance metric that combines bilateral top-$K$ singular subspace overlap ($S_{\mathrm{bi}}$) with a directional energy containment gap ($\Delta_{\mathrm{dir}}$), naturally invariant to arbitrary invertible factor rewrites ($GL(r)$ gauge freedom) and positive adapter rescaling (a $1{,}024\times$ natural confounder across 237 numeric Kohya headers out of 300 audited Civitai originals):

$$S_{\mathrm{DCA}}(q, p; \lambda) = S_{\mathrm{bi}}(q, p) + \lambda \max\bigl(0,\; \Delta_{\mathrm{dir}}(p \to q)\bigr)$$

paired with finite-sample **Split Conformal** threshold calibration across all four open-set gallery scenarios (`{C,P}`-both, `P`-only, `C`-only, and sourceless abstention), plus reverse-descendant and shared-trained-ancestor collateral audits.

### Key Headline Findings
- **Cross-step drift reduction**: by **56%–67%** at standard learning rates ($\le 10^{-4}$; turning over under aggressive $\mathrm{lr}=3\times 10^{-4}$) (`results/dc_sub_validation.json`, `results/v4_gpu_lr_sensitivity_n15.json`).
- **Hard-sibling & collateral-branch recovery**: lifts worst-case hard-sibling recall from **51/120** to **120/120** at **1/120 empirical FPIR** (`99.6%` referral precision, `F1 = 0.998`, under a family-level Split Conformal bound of $\alpha = 7.7\%$), and achieves **14–15/15** exact referral sets at steps 360–600 on shared-trained-ancestor collateral forks (`Collat-15`, vs. **0/15** for symmetric baselines under frozen thresholds; `results/v7_collat15_summary.json`).
- **Witness-free directionality & age decoupling**: **88.8%–92.7%** ($P\to D$) and **73.8%–88.7%** ($C\to D$) ancestor-vs.-descendant orientation accuracy without witness checkpoints, with partial Spearman $\rho = +0.534$ ($p = 8.7\times 10^{-37}$) on 480 equal-age pairs controlling for log-norm ratio (`results/v7_cpu_reviewer_audit.json`).
- **Disjoint `DEV -> CAL -> TEST` Conformal & COLM 2026 spectral audits**: verified over 200 random splits on Pub-SD15/SDXL and benchmarked against weight-only spectral fingerprint adaptations (`results/v7_cpu_reviewer_audit.json`).
- **2×2×2 factorial confounder ablation** (`results/v4_factorial_2x2x2_n12_summary.json`, $n=12$ balanced RGB families, 96 sibling branches) disentangling shared initialization, training data, and RNG streams.
- **Scaled-up high-res, LR & collateral stress suites** (`results/v4_rgb512_rank16_long_n15_summary.json`, `results/v4_gpu_lr_sensitivity_n15.json`, and `results/v7_collat15_summary.json`, $n=15$ balanced RGB families each) frozen locally prior to execution in `protocol_v4_scaleup_frozen.json` (`0eb37228`) and `protocol_v5_collateral_frozen.json` (`be67c13c`).
- **Public-origin controlled continuations & wild cases**: 230 test continuation chains built from 300 strictly distinct Civitai originals (200 SD 1.5 + 100 SDXL, zero reuse, `results/public_full_dc_sub.json`) plus wild Rank-32 community pairs (`results/civitai_real_cases.json`).

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify DC-Sub Core Implementation & Mathematical Invariances

Run the standalone self-test (verifies $GL(r)$ gauge invariance, scalar invariance, $\Delta_{\mathrm{dir}}$ antisymmetry, and Split Conformal quantile calibration):

```bash
python dc_sub.py --self-test
```

Score any two `.safetensors` LoRA checkpoints directly (supports both PEFT `.lora_A/.lora_B` and Kohya `.lora_down/.lora_up` naming):

```bash
python dc_sub.py --candidate path/to/candidate_parent.safetensors --query path/to/query_child.safetensors
```

### 3. Reproduce Manuscript Metrics & All Figures from Archived Results

All raw score matrices and JSON summaries reported in the paper are archived in `results/` (no third-party weights required):

```bash
# Reproduce DC-Sub cross-step drift mitigation, Drift-15, and HiddenStep-80 Split Conformal tables:
python scripts/05_validate_dc_sub.py

# Regenerate all publication figures (saved to figures/*.pdf and figures/*.png):
python scripts/11_generate_figures.py
```

---

## Cryptographic Verification of Protocol-Frozen Verification Suites

Before executing follow-up verification benchmarks (`protocol_v2_frozen.json`, `protocol_v4_scaleup_frozen.json`, and `protocol_v5_collateral_frozen.json`), scoring rules, failure criteria, and script SHA-256 digests were frozen locally prior to execution. The frozen scripts are preserved **byte-for-byte** in `scripts/` so reviewers can verify integrity:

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
├── dc_sub.py                             # Standalone gauge/scale-invariant DC-Sub + Split Conformal module & CLI
├── protocol_v2_frozen.json               # Frozen v2 verification protocol & script SHA-256 checksums
├── protocol_v4_scaleup_frozen.json       # Frozen v4 scale-up protocol (LR-Sens, RGB512-Long, Fac-2x2x2)
├── protocol_v5_collateral_frozen.json    # Frozen v5 shared-trained-ancestor collateral protocol (Collat-15)
├── requirements.txt                      # Python package requirements
├── LICENSE                               # MIT License
├── scripts/
│   ├── 01_explore_r47_rich_metrics.py               # Multi-step geometric score extraction (Drift-15)
│   ├── 02_comprehensive_validation.py               # HardSib-60 comprehensive validation & DET curves
│   ├── 03_cpu_robustness_and_civitai_cases.py       # Pruning/noise/quantization/SVD robustness & wild Civitai cases
│   ├── 04_score_r32_hidden_steps.py                 # HiddenStep-80 random continuation-step benchmark (43-760 steps)
│   ├── 05_validate_dc_sub.py                        # DC-Sub drift mitigation & Split Conformal evaluation
│   ├── 06_r46_r47_dc_sub_frozen.py                  # Frozen CAL->TEST transfer on HardSib-60 & Drift-15
│   ├── 07_two_stage_retrieval_benchmark.py          # Subspace-sketch + exact DC-Sub latency benchmark
│   ├── 08_gpu_factorial_2x2x2.py                    # 2x2x2 (init x data x RNG) factorial ablation pilot
│   ├── 09_gpu_rgb512_rank16_long.py                 # 512px rank-16 long-horizon (1200-step) pilot
│   ├── 10_dc_sub_public_gallery.py                  # Public SD1.5 gallery pilot evaluation
│   ├── 10b_dc_sub_full_public.py                    # Full 230 public Civitai continuation chains (SD1.5 + SDXL)
│   ├── 11_generate_figures.py                       # Reproduces manuscript figures directly from results/
│   ├── 12_audit_conformal_and_stats.py              # Exact Clopper-Pearson CIs & family-level Split Conformal audit
│   ├── 14_cpu_baselines_and_gating.py               # [FROZEN SHA-256] Directionality baselines, soft gating, 4-scenario tables
│   ├── 15_cpu_simhash_200gallery_recall.py          # [FROZEN SHA-256] 200-public-distractor SimHash Recall@M benchmark
│   ├── 16_gpu_lr_sensitivity.py                     # [FROZEN SHA-256] Learning-rate sensitivity pilot
│   ├── 17_cpu_v3_comprehensive_audit.py             # Post-review CPU ablations (I0, D600 robustness, Witness Overlap, K sweep)
│   ├── 18_gpu_scaleup_v4.py                         # [FROZEN SHA-256] Scale-up suites (LR-Sens n=15, RGB512 n=15, Fac n=12)
│   ├── 19_cpu_v7_reviewer_audit.py                  # v7 CPU audit: 300-original inventory, DEV/CAL/TEST, referral prec., age decoupling, COLM 2026 baselines
│   ├── 20_gpu_shared_trained_ancestor_collateral.py # [FROZEN SHA-256] Collat-15 shared-trained-ancestor collateral benchmark
│   └── freeze_protocol_v2.py                        # Script used to generate protocol_v2_frozen.json
└── results/
    ├── r46_dc_sub_raw.csv, r47_rich_scores.csv, r32_hidden_steps_scores.csv
    ├── factorial_2x2x2_raw.csv, rgb512_rank16_long_raw.csv, v2_gpu_lr_sensitivity_raw.csv
    ├── v7_collat15_raw.csv, v7_collat15_summary.json, v7_cpu_reviewer_audit.json
    └── *.json                                       # All verified summary, DET, robustness, conformal, and public-chain outputs
```

> **Note on Checkpoint Paths & Third-Party Weights:**  
> To respect third-party licenses and keep this repository lightweight, we do **not** redistribute public Civitai `.safetensors` weights or generated images. Scripts `01`–`04`, `06`–`10b`, `12`, and `14`–`20` retain their original experimental path constants (in particular frozen scripts are kept byte-for-byte intact to preserve their SHA-256 hashes); update those directory constants when re-running against local checkpoints. All archived score matrices and JSON outputs are included in `results/` for immediate verification and figure regeneration.

---

## Citation

If you find this code or benchmark useful in your research, please cite:

```bibtex
@article{fan2026dcsub,
  title   = {Ranking Outlives Thresholds: Asymmetric Subspace Screening for {LoRA} Provenance under Continued Fine-Tuning},
  author  = {Fan, Jia and Jing, Qilin and Wang, Haocheng and Qi, Chao},
  journal = {Neurocomputing (Under Review)},
  year    = {2026}
}
```

## Acknowledgements

This work was supported in part by the Key Program of the National Natural Science Foundation of China (Grant No. 62631024).

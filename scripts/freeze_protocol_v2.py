"""Freeze Protocol v2 with script SHA-256 bindings BEFORE executing any v2 experiment."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision")
SCRIPTS = [
    ROOT / "scripts/14_cpu_baselines_and_gating.py",
    ROOT / "scripts/15_cpu_simhash_200gallery_recall.py",
    ROOT / "scripts/16_gpu_lr_sensitivity.py",
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


protocol = {
    "status": "FROZEN_BEFORE_V2_EXECUTION",
    "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    "script_sha256": {p.name: sha256(p) for p in SCRIPTS},
    "rules": {
        "lambda": {
            "primary_value": 1.0,
            "rationale": "A priori untuned unit weight; sensitivity over {0.0, 0.5, 1.0, 1.5, 2.0} reported separately.",
        },
        "gating_and_reverse_negatives": {
            "primary_mode": "Mode 1 (No gating; Delta_dir reported strictly as directional annotation).",
            "optional_mode": "Mode 2 (Soft gating: filter p if Delta_dir(p->q) < min(0, q_0.05(CAL true-parent Delta_dir))).",
            "reverse_negative_definition": (
                "Query=P, gallery contains descendant D (no true upstream). Under Mode 1, report un-gated referral rate "
                "and fraction annotated as descendant (Delta_dir < 0). Under Mode 2, report descendant rejection/abstention rate "
                "alongside true-parent/ancestor recall impact on R46, R47, Pub-SD15, and Pub-SDXL."
            ),
        },
        "directionality_pre_specified_signs": {
            "dir_norm_ratio": "log||U_q||_F - log||U_p||_F > 0 => p is ancestor",
            "dir_eff_rank": "r_eff(q) - r_eff(p) > 0 => p is ancestor (Shannon spectral entropy)",
            "dir_stable_rank": "srank(q) - srank(p) > 0 => p is ancestor (||U||_F^2 / ||U||_2^2)",
            "dir_mother_kurt": "kurt(p) - kurt(q) > 0 => p is ancestor (MoTHer-style excess kurtosis on U)",
            "dir_energy_asym": "psi_bi(p->q) - psi_bi(q->p) > 0 => p is ancestor",
            "alpha_scaling_note": "One-sided alpha-scaling is explicitly labeled as a constructive scale attack.",
        },
        "rank_margin_baselines": {
            "separation": "Strictly separated by gallery scenario: CP-both, C-only, P-only, Empty.",
        },
        "simhash_200gallery_recall": {
            "primary_sketch": "Top-1 left singular vector per aligned 128-module SD1.5 U-Net scope (raw and sign-canonicalized).",
            "exploratory_sketch": "Top-K=6 canonicalized left singular basis sketch.",
            "distractors": "200 real public SD1.5 adapters strictly aligned to identical 128 modules.",
        },
        "statistical_reporting": {
            "small_n_proportions": "Exact Clopper-Pearson 95% binomial CIs.",
            "small_n_auc": "For n <= 16 when AUC=1.0, report point estimate only and explicitly note n<=16 perfect separation without degenerate bootstrap/DeLong CI.",
            "shang_oracle": "Oracle@FPIR<=5% computed symmetrically across ALL methods and explicitly labeled ORACLE.",
            "neural_lineage_audit": "Sign-flip check reported strictly to diagnose Stage-3 data proximity; never used as a valid baseline.",
        },
        "gpu_lr_sensitivity": {
            "design": "3 balanced 256px RGB families; Stage 1 fixed at lr=1e-4; downstream C->D, I2->I3ind, J2->J3 run at lr in {5e-5, 1e-4, 3e-4}.",
            "failure_criterion": "Top-1 < 3/3 or median margin <= 0 at any checkpoint (60..600).",
            "threshold_reporting": "Main metrics are Top-1, margin, drift reduction, Delta_dir trajectory; LOFO recall labeled reference-only.",
        },
    },
    "narrative_decision_table": [
        "If effective_rank or stable_rank directionality accuracy is within 2 percentage points of Delta_dir on clean benchmarks, position Delta_dir as a unified quantity providing BOTH drift compensation and directionality rather than claiming uniqueness for directionality.",
        "If DC-Sub fails at lr=3e-4 under the pre-specified criterion, report the failure openly in Results and narrow the valid operating regime in Limitations.",
        "If primary SimHash Recall@20 drops below 95% at prolonged steps, explicitly report the recall-latency trade-off in the Efficiency section.",
    ],
    "full_reporting_clause": "All pre-specified v2 experiments and metrics will be reported in the main text or appendix regardless of outcome.",
}

out_path = ROOT / "protocol_v2_frozen.json"
out_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
print("FROZEN:", out_path)
print("Hashes:", json.dumps(protocol["script_sha256"], indent=2))

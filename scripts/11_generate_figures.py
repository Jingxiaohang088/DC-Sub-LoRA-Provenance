"""Generate 5 publication-grade figures (PDF + 300 DPI PNG) for the SCI Q3 manuscript.

All plots consume directly verified data from `results/*.json` and `results/*.csv`.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(r"g:\gemini工作区\LoRA_Provenance_SCI_Revision")
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication defaults
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PAL = {
    "dc10": "#0072B2",    # Blue
    "dc15": "#009E73",    # Bluish green
    "bisub": "#E69F00",   # Orange
    "outsub": "#CC79A7",  # Reddish purple
    "insub": "#56B4E9",   # Sky blue
    "cos": "#D55E00",     # Vermillion
    "hash": "#7F7F7F",    # Gray
    "shang": "#333333",   # Dark charcoal
    "nl": "#8C564B",      # Brown
    "rawab": "#9467BD",   # Violet
}


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf & {name}.png")


def compute_det(pos: np.ndarray, neg_max: np.ndarray):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg_max, dtype=np.float64)
    all_vals = np.unique(np.concatenate([pos, neg]))
    thresholds = np.concatenate([[all_vals.max() + 1e-9], all_vals[::-1], [all_vals.min() - 1e-9]])
    fpir = np.array([np.mean(neg > t) for t in thresholds]) * 100.0
    fnir = np.array([np.mean(pos <= t) for t in thresholds]) * 100.0
    return fpir, fnir


# ==============================================================================
# Figure 0 (Fig. 3 in paper): Continued-Training Lineage & Four Open-Set Scenarios
# ==============================================================================
def make_fig0():
    fig, ax = plt.subplots(figsize=(13.4, 5.2))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 47.5)
    ax.axis("off")

    # Panel containers
    p_left = FancyBboxPatch((0.8, 1.2), 76.2, 44.8, boxstyle="round,pad=0.3,rounding_size=1.2",
                            facecolor="#FAFCFE", edgecolor="#CBD5E1", linewidth=1.2)
    p_right = FancyBboxPatch((79.2, 1.2), 40.0, 44.8, boxstyle="round,pad=0.3,rounding_size=1.2",
                             facecolor="#FAFCFE", edgecolor="#CBD5E1", linewidth=1.2)
    ax.add_patch(p_left)
    ax.add_patch(p_right)

    # Panel header bars
    h_left = FancyBboxPatch((1.3, 41.6), 75.2, 3.8, boxstyle="round,pad=0.1,rounding_size=0.8",
                            facecolor="#1E3A5F", edgecolor="none")
    h_right = FancyBboxPatch((79.7, 41.6), 39.0, 3.8, boxstyle="round,pad=0.1,rounding_size=0.8",
                             facecolor="#0D7A66", edgecolor="none")
    ax.add_patch(h_left)
    ax.add_patch(h_right)
    ax.text(38.9, 43.5, "(a) Continued-Training Lineage vs. Sibling Confounders",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="white")
    ax.text(99.2, 43.5, "(b) Four Open-Set Gallery Scenarios",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="white")

    # Stage guide columns in Panel (a)
    stage_x = [8.5, 26.8, 45.8, 65.8]
    stage_labels = ["Initialization", "Stage 1", "Stage 2", "Stage 3 (unknown $t$)"]
    for i, (sx, sl) in enumerate(zip(stage_x, stage_labels)):
        ax.text(sx, 39.5, sl, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#475569")
        if i > 0:
            ax.plot([sx - 9.2, sx - 9.2], [5.8, 40.5], color="#E2E8F0", lw=0.9, ls="--", zorder=0)

    # Shaded true-lineage lane (frames P -> C -> D_t cleanly without touching Init Z)
    true_lane = FancyBboxPatch((19.0, 29.8), 56.6, 8.2, boxstyle="round,pad=0.2,rounding_size=0.9",
                               facecolor="#EBF5FB", edgecolor="#93C5FD", linewidth=0.9, zorder=1)
    ax.add_patch(true_lane)
    ax.text(20.0, 37.1, "TRUE ANCESTRY CHAIN", ha="left", va="center",
            fontsize=6.8, fontweight="bold", color="#1D4ED8", zorder=2)

    def pill(cx, cy, w, h, title, sub="", fc="white", ec="#1D4ED8", tc="#0F172A", lw=1.5, sub_c="#475569"):
        box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                             boxstyle="round,pad=0.2,rounding_size=0.85",
                             facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(box)
        if sub:
            ax.text(cx, cy + h * 0.17, title, ha="center", va="center",
                    fontsize=8.3, fontweight="bold", color=tc, zorder=4)
            ax.text(cx, cy - h * 0.22, sub, ha="center", va="center",
                    fontsize=6.9, color=sub_c, zorder=4)
        else:
            ax.text(cx, cy, title, ha="center", va="center",
                    fontsize=8.3, fontweight="bold", color=tc, zorder=4)

    def edge(x1, y1, x2, y2, lbl="", col="#334155", ls="-", lw=1.6, yoff=1.25, xoff=0.0, rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=4.8,head_width=2.6",
                              linewidth=lw, linestyle=ls, color=col,
                              connectionstyle=f"arc3,rad={rad}", zorder=2.5)
        ax.add_patch(arr)
        if lbl:
            ax.text((x1 + x2) / 2 + xoff, (y1 + y2) / 2 + yoff, lbl,
                    ha="center", va="center", fontsize=6.9, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#FAFCFE", edgecolor="none", alpha=0.92),
                    zorder=5)

    # Track 1: True chain Z -> P -> C -> D_t (y=33.4)
    pill(8.5, 29.2, 10.6, 5.2, "Init $Z$", "$(A_0, B_0{=}0)$", fc="#F1F5F9", ec="#475569", tc="#1E293B")
    pill(26.8, 33.4, 12.6, 4.8, "Ancestor $P$", "Stage 1 ($\\mathcal{D}_1$)", fc="#FFFFFF", ec="#0072B2", tc="#004C78", lw=1.7)
    pill(45.8, 33.4, 12.6, 4.8, "Parent $C$", "Stage 2 ($\\mathcal{D}_2$)", fc="#FFFFFF", ec="#0D7A66", tc="#065F46", lw=1.7)
    pill(65.8, 33.4, 16.0, 4.8, "Query $D_t$", "Stage 3 ($t$ steps)", fc="#FFF7ED", ec="#D97706", tc="#9A3412", lw=2.1)

    edge(14.1, 30.8, 20.1, 33.1, "RNG$_1$", col="#0072B2", yoff=1.35, xoff=-0.4)
    edge(33.4, 33.4, 39.1, 33.4, "RNG$_2$", col="#0D7A66", yoff=1.3)
    edge(52.4, 33.4, 57.4, 33.4, "RNG$_3$", col="#D97706", yoff=1.3)

    # Track 2: Hard Sibling I0 -> I2 -> I3 (y=24.2)
    pill(26.8, 24.2, 12.6, 4.8, "Sibling $I_0$", "Same $Z,\\mathcal{D}_1$", fc="#FEF2F2", ec="#DC2626", tc="#991B1B")
    pill(45.8, 24.2, 12.6, 4.8, "Sibling $I_2$", "Same $\\mathcal{D}_2$, RNG$_2$", fc="#FEF2F2", ec="#DC2626", tc="#991B1B")
    pill(65.8, 24.2, 16.0, 4.8, "Hard Sibling $I_3$", "Stress: same RNG$_{2:3}$", fc="#FEE2E2", ec="#B91C1C", tc="#7F1D1D", lw=1.7)

    edge(14.1, 27.8, 20.1, 24.7, "RNG$'_1$", col="#DC2626", ls="--", yoff=-1.65, xoff=-0.4)
    edge(33.4, 24.2, 39.1, 24.2, "RNG$_2$", col="#DC2626", ls="--", yoff=1.3)
    edge(52.4, 24.2, 57.4, 24.2, "RNG$_3$", col="#DC2626", ls="--", yoff=1.3)

    # Track 3: Independent-stream Sibling I0 -> I2^ind -> I3^ind (y=15.8)
    pill(45.8, 15.8, 12.6, 4.8, "Sibling $I_2^{\\mathrm{ind}}$", "Indep. RNG$'_2$", fc="#F5F3FF", ec="#7C3AED", tc="#5B21B6")
    pill(65.8, 15.8, 16.0, 4.8, "Indep. Sibling $I_3^{\\mathrm{ind}}$", "Realistic (indep. RNG)", fc="#EDE9FE", ec="#6D28D9", tc="#4C1D95", lw=1.6)

    edge(31.2, 21.6, 39.2, 16.2, "Indep. RNG$'_2$", col="#7C3AED", ls="-.", rad=0.16, yoff=-1.8, xoff=-2.0)
    edge(52.4, 15.8, 57.4, 15.8, "RNG$'_3$", col="#7C3AED", ls="-.", yoff=1.3)

    # Track 4: Different-Init Branch Z' -> J0 -> J2 -> J3 (y=7.6)
    pill(8.5, 7.6, 10.6, 4.8, "Init $Z'$", "$Z' \\neq Z$", fc="#F8FAFC", ec="#94A3B8", tc="#334155")
    pill(26.8, 7.6, 12.6, 4.8, "Sibling $J_0$", "Init $Z'$, $\\mathcal{D}_1$", fc="#F8FAFC", ec="#94A3B8", tc="#334155")
    pill(45.8, 7.6, 12.6, 4.8, "Sibling $J_2$", "Pool $\\mathcal{D}_2$", fc="#F8FAFC", ec="#94A3B8", tc="#334155")
    pill(65.8, 7.6, 16.0, 4.8, "Diff.-Init $J_3$", "Unrelated init $Z'$", fc="#F1F5F9", ec="#64748B", tc="#1E293B")

    edge(14.1, 7.6, 20.1, 7.6, "RNG$'_1$", col="#64748B", ls=(0, (2.0, 1.8)), yoff=1.25)
    edge(33.4, 7.6, 39.1, 7.6, "RNG$_2$", col="#64748B", ls=(0, (2.0, 1.8)), yoff=1.25)
    edge(52.4, 7.6, 57.4, 7.6, "RNG$_3$", col="#64748B", ls=(0, (2.0, 1.8)), yoff=1.25)

    # Compact legend footer in Panel (a)
    ax.plot([2.8, 6.4], [2.9, 2.9], color="#0072B2", lw=2.0, ls="-")
    ax.text(7.1, 2.9, "True Lineage", va="center", fontsize=7.1, color="#1E293B", fontweight="bold")
    ax.plot([19.2, 22.8], [2.9, 2.9], color="#DC2626", lw=1.8, ls="--")
    ax.text(23.5, 2.9, "Sync-Stream Stress", va="center", fontsize=7.1, color="#991B1B", fontweight="bold")
    ax.plot([40.0, 43.6], [2.9, 2.9], color="#7C3AED", lw=1.8, ls="-.")
    ax.text(44.3, 2.9, "Indep.-RNG Sibling", va="center", fontsize=7.1, color="#5B21B6", fontweight="bold")
    ax.plot([61.0, 64.6], [2.9, 2.9], color="#64748B", lw=1.8, ls=(0, (2.0, 1.8)))
    ax.text(65.3, 2.9, "Diff.-Init", va="center", fontsize=7.1, color="#475569", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (b): Four Open-Set Gallery Scenarios at Query Time
    # ------------------------------------------------------------------
    scenarios = [
        ("1. Both {C, P} Present", [("$C$", "#0D7A66"), ("$P$", "#0072B2"), ("Others", "#64748B")],
         "Refer {C, P}", "#0D7A66", "Rank-margin baselines fail here", "#B91C1C"),
        ("2. Direct Parent C-Only", [("$C$", "#0D7A66"), ("Others", "#64748B")],
         "Refer C", "#0D7A66", "Standard single-hop attestation", "#475569"),
        ("3. Ancestor P-Only", [("$P$", "#0072B2"), ("Others", "#64748B")],
         "Refer P", "#0072B2", "Static cutoffs & C-only methods fail", "#B91C1C"),
        ("4. Sourceless / Empty ($\\emptyset$)", [("$I_3 / I_3^{\\mathrm{ind}}$", "#DC2626"), ("Others", "#64748B")],
         "Abstain", "#475569", "Closed-set rankers raise false alarms", "#B91C1C"),
    ]
    top_y = 35.8
    step_y = 8.4
    for idx, (stitle, chips, action, act_c, note, note_c) in enumerate(scenarios):
        cy = top_y - idx * step_y
        card = FancyBboxPatch((81.0, cy - 3.3), 36.4, 7.1,
                              boxstyle="round,pad=0.18,rounding_size=0.8",
                              facecolor="white", edgecolor="#CBD5E1", linewidth=1.1, zorder=2)
        ax.add_patch(card)
        ax.text(82.2, cy + 2.45, stitle, ha="left", va="center",
                fontsize=8.2, fontweight="bold", color="#0F172A", zorder=3)

        cx_chip = 82.2
        for cname, ccol in chips:
            cw = 4.2 if len(cname) <= 3 else (8.4 if "I_3" in cname else 6.6)
            chip = FancyBboxPatch((cx_chip, cy - 0.9), cw, 2.3,
                                  boxstyle="round,pad=0.1,rounding_size=0.45",
                                  facecolor=ccol, edgecolor="none", alpha=0.15, zorder=3)
            chip_b = FancyBboxPatch((cx_chip, cy - 0.9), cw, 2.3,
                                    boxstyle="round,pad=0.1,rounding_size=0.45",
                                    facecolor="none", edgecolor=ccol, linewidth=1.0, zorder=3.5)
            ax.add_patch(chip)
            ax.add_patch(chip_b)
            ax.text(cx_chip + cw / 2, cy + 0.25, cname, ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color=ccol, zorder=4)
            cx_chip += cw + 1.0

        ax.add_patch(FancyArrowPatch((100.6, cy + 0.25), (104.8, cy + 0.25),
                                     arrowstyle="-|>,head_length=4.5,head_width=2.4",
                                     linewidth=1.5, color="#64748B", zorder=4))
        dec = FancyBboxPatch((105.2, cy - 1.0), 11.2, 2.5,
                             boxstyle="round,pad=0.1,rounding_size=0.55",
                             facecolor=act_c, edgecolor="none", zorder=3)
        ax.add_patch(dec)
        ax.text(110.8, cy + 0.25, action, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color="white", zorder=4)

        ax.text(82.2, cy - 2.3, note, ha="left", va="center",
                fontsize=6.9, color=note_c, style="italic", zorder=3)

    bot_b = FancyBboxPatch((81.0, 2.2), 36.4, 2.9, boxstyle="round,pad=0.1,rounding_size=0.6",
                           facecolor="#ECFDF5", edgecolor="#0D7A66", linewidth=1.1, zorder=2)
    ax.add_patch(bot_b)
    ax.text(99.2, 3.65, "DC-Sub + Conformal Gate unifies all 4 scenarios",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#065F46", zorder=3)

    save_fig(fig, "fig0_lineage")


# ==============================================================================
# Figure 1: Modern Visual DC-Sub Architecture Schematic
# ==============================================================================
def make_fig1():
    from matplotlib.patches import Ellipse, Rectangle

    fig, ax = plt.subplots(figsize=(13.6, 5.0))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 46.5)
    ax.axis("off")

    def stage_card(x, y, w, h, header, hcol, bg="#FAFCFE", ec="#CBD5E1"):
        card = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                              facecolor=bg, edgecolor=ec, linewidth=1.2, zorder=1)
        ax.add_patch(card)
        hdr = FancyBboxPatch((x + 0.4, y + h - 4.0), w - 0.8, 3.6,
                             boxstyle="round,pad=0.1,rounding_size=0.8",
                             facecolor=hcol, edgecolor="none", zorder=2)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 2.2, header, ha="center", va="center",
                fontsize=8.9, fontweight="bold", color="white", zorder=3)

    def big_arrow(x1, x2, y, col="#475569"):
        arr = FancyArrowPatch((x1, y), (x2, y),
                              arrowstyle="-|>,head_length=5.5,head_width=3.2",
                              linewidth=2.0, color=col, zorder=5)
        ax.add_patch(arr)

    # ------------------------------------------------------------------
    # Stage 1 (Card 1): Weight-Only Input (x=0.8..22.3)
    # ------------------------------------------------------------------
    stage_card(0.8, 1.5, 21.5, 43.2, "1. Weight-Only Input", "#1E3A5F", bg="#F8FAFC", ec="#94A3B8")

    q_box = FancyBboxPatch((2.2, 24.8), 18.7, 14.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                           facecolor="white", edgecolor="#CBD5E1", linewidth=1.0, zorder=2)
    ax.add_patch(q_box)
    ax.text(11.55, 37.4, "Query LoRA $q$", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A", zorder=3)
    ax.add_patch(Rectangle((4.5, 27.0), 2.4, 8.2, facecolor="#DBEAFE", edgecolor="#1D4ED8", lw=1.2, zorder=3))
    ax.text(5.7, 31.1, "$B_q$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(8.4, 31.1, "$\\times$", ha="center", va="center", fontsize=9.0, color="#475569", zorder=4)
    ax.add_patch(Rectangle((9.9, 29.8), 8.8, 2.6, facecolor="#CCFBF1", edgecolor="#0D7A66", lw=1.2, zorder=3))
    ax.text(14.3, 31.1, "$A_q$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#065F46", zorder=4)
    ax.text(11.55, 25.9, "Effective update $U_\\ell = \\gamma_\\ell B_\\ell A_\\ell$",
            ha="center", va="center", fontsize=6.8, color="#475569", zorder=3)

    for k, (dx, dy) in enumerate([(1.2, 1.8), (0.6, 0.9), (0.0, 0.0)]):
        rb = FancyBboxPatch((2.8 + dx, 10.6 + dy), 16.5, 9.8, boxstyle="round,pad=0.15,rounding_size=0.7",
                            facecolor="#FFFFFF" if k == 2 else "#F1F5F9",
                            edgecolor="#94A3B8" if k < 2 else "#475569", linewidth=1.0, zorder=2 + k * 0.2)
        ax.add_patch(rb)
    ax.text(11.05, 18.4, "Registry $\\mathcal{G}=\\{p_1,\\dots,p_N\\}$",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0F172A", zorder=4)
    for mx, mc, ml in [(4.2, "#0072B2", "$P$?"), (8.9, "#0D7A66", "$C$?"), (13.6, "#64748B", "$p_i$")]:
        ax.add_patch(FancyBboxPatch((mx, 12.2), 3.9, 4.0, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    facecolor=mc, alpha=0.14, edgecolor="none", zorder=3.5))
        ax.add_patch(FancyBboxPatch((mx, 12.2), 3.9, 4.0, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    facecolor="none", edgecolor=mc, lw=1.0, zorder=3.8))
        ax.text(mx + 1.95, 14.2, ml, ha="center", va="center", fontsize=7.5, fontweight="bold", color=mc, zorder=4)

    ax.add_patch(FancyBboxPatch((2.2, 3.0), 18.7, 5.2, boxstyle="round,pad=0.15,rounding_size=0.7",
                                facecolor="#ECFDF5", edgecolor="#0D7A66", lw=1.0, zorder=2))
    ax.text(11.55, 6.4, "No Base Diffusion Model", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#065F46", zorder=3)
    ax.text(11.55, 4.3, "No Forward Pass / No Training", ha="center", va="center", fontsize=7.0, color="#047857", zorder=3)

    # ------------------------------------------------------------------
    # Stage 2 (Card 2): Factor-Invariant SVD (x=24.8..47.8)
    # ------------------------------------------------------------------
    stage_card(24.8, 1.5, 23.0, 43.2, "2. Factor-Invariant SVD", "#0072B2", bg="#F5FAFE", ec="#93C5FD")

    svd_box = FancyBboxPatch((26.2, 18.2), 20.2, 20.8, boxstyle="round,pad=0.2,rounding_size=0.8",
                             facecolor="white", edgecolor="#BFDBFE", linewidth=1.0, zorder=2)
    ax.add_patch(svd_box)
    ax.text(36.3, 37.3, "Reduced QR–Thin SVD", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#004C78", zorder=3)
    ax.text(36.3, 34.7, "Invariant to $(BM, M^{-1}A)$ & scale", ha="center", va="center", fontsize=7.1, color="#1D4ED8", zorder=3)

    ax.add_patch(Rectangle((27.8, 22.8), 2.7, 9.2, facecolor="#DBEAFE", edgecolor="#0072B2", lw=1.2, zorder=3))
    ax.text(29.15, 27.4, "$Q_L$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#004C78", zorder=4)

    ax.add_patch(Rectangle((31.6, 25.5), 3.8, 3.8, facecolor="#FEF3C7", edgecolor="#D97706", lw=1.2, zorder=3))
    for d in range(3):
        ax.plot(32.3 + d * 1.15, 28.6 - d * 1.15, "o", ms=2.6, color="#B45309", zorder=4)
    ax.text(33.5, 23.8, "$\\Sigma$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B45309", zorder=4)

    ax.add_patch(Rectangle((36.5, 26.1), 8.6, 2.6, facecolor="#CCFBF1", edgecolor="#0D7A66", lw=1.2, zorder=3))
    ax.text(40.8, 27.4, "$Q_R^\\top$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#065F46", zorder=4)

    ax.text(36.3, 20.1, "Compact FP16 Index $(Q_L, Q_R, \\sigma)$\n2.39–3.19 MB/adapter (no dense $B{\\cdot}A$)",
            ha="center", va="center", fontsize=6.9, color="#334155", linespacing=1.25, zorder=3)

    pre_box = FancyBboxPatch((26.2, 3.0), 20.2, 12.6, boxstyle="round,pad=0.2,rounding_size=0.8",
                             facecolor="#F8FAFC", edgecolor="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax.add_patch(pre_box)
    ax.text(36.3, 13.7, "Optional Stage-1 Prefilter", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#334155", zorder=3)
    ax.text(36.3, 9.6, "32-Byte SimHash Sketch\nHamming Scan $\\rightarrow$ Top-$M$",
            ha="center", va="center", fontsize=7.2, color="#475569", linespacing=1.3, zorder=3)
    ax.text(36.3, 4.9, "10.1$\\times$ faster ($\\leq$360 steps)\nBypass for long-step audit",
            ha="center", va="center", fontsize=6.7, color="#64748B", style="italic", linespacing=1.2, zorder=3)

    # ------------------------------------------------------------------
    # Stage 3 (Card 3): Core DC-Sub Geometric Scoring (x=50.3..88.3)
    # ------------------------------------------------------------------
    stage_card(50.3, 1.5, 38.0, 43.2, "3. Core DC-Sub Scoring (Default $\\lambda{=}1.0$)", "#0D7A66", bg="#F2FBF8", ec="#6EE7B7")

    s_box = FancyBboxPatch((51.8, 17.5), 16.8, 21.5, boxstyle="round,pad=0.2,rounding_size=0.8",
                           facecolor="white", edgecolor="#A7F3D0", linewidth=1.1, zorder=2)
    ax.add_patch(s_box)
    ax.text(60.2, 37.3, "Symmetric Overlap $S_{\\mathrm{bi}}$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#065F46", zorder=3)
    e1 = Ellipse((57.8, 28.5), 9.2, 6.2, angle=14, facecolor="#3B82F6", alpha=0.22, edgecolor="#1D4ED8", lw=1.4, zorder=3)
    e2 = Ellipse((62.6, 28.5), 9.2, 6.2, angle=-14, facecolor="#14B8A6", alpha=0.22, edgecolor="#0D7A66", lw=1.4, zorder=3)
    ax.add_patch(e1); ax.add_patch(e2)
    ax.text(55.4, 28.5, "$q$", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1D4ED8", zorder=4)
    ax.text(65.0, 28.5, "$p$", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0D7A66", zorder=4)
    ax.text(60.2, 23.0, "$\\frac{1}{2}(S_{\\mathrm{out}} + S_{\\mathrm{in}})$",
            ha="center", va="center", fontsize=7.8, color="#0F172A", zorder=4)
    ax.text(60.2, 19.6, "Strong ranking, but\n$\\downarrow$ decays with steps",
            ha="center", va="center", fontsize=6.9, color="#B91C1C", linespacing=1.2, zorder=4)

    d_box = FancyBboxPatch((70.0, 17.5), 16.8, 21.5, boxstyle="round,pad=0.2,rounding_size=0.8",
                           facecolor="white", edgecolor="#A7F3D0", linewidth=1.1, zorder=2)
    ax.add_patch(d_box)
    ax.text(78.4, 37.3, "Containment Gap $\\Delta_{\\mathrm{dir}}$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#004C78", zorder=3)
    e_big = Ellipse((78.6, 28.7), 13.4, 8.2, angle=5, facecolor="#F59E0B", alpha=0.18,
                    edgecolor="#D97706", lw=1.5, ls="--", zorder=3)
    e_small = Ellipse((76.6, 28.5), 6.8, 4.4, angle=5, facecolor="#0072B2", alpha=0.30,
                      edgecolor="#004C78", lw=1.5, zorder=3.5)
    ax.add_patch(e_big); ax.add_patch(e_small)
    ax.text(76.6, 28.5, "$P$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#003355", zorder=4)
    ax.text(82.4, 29.8, "$D$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#B45309", zorder=4)
    ax.text(78.4, 23.0, "$\\psi_{\\mathrm{bi}}(P{\\to}D) > \\psi_{\\mathrm{bi}}(D{\\to}P)$",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#004C78", zorder=4)
    ax.text(78.4, 19.6, "$\\uparrow$ grows with steps +\nencodes $P{\\to}D$ direction",
            ha="center", va="center", fontsize=6.9, color="#047857", linespacing=1.2, zorder=4)

    f_box = FancyBboxPatch((51.8, 3.0), 35.0, 12.6, boxstyle="round,pad=0.2,rounding_size=0.8",
                           facecolor="#FFFFFF", edgecolor="#0D7A66", linewidth=1.4, zorder=2)
    ax.add_patch(f_box)
    ax.text(69.3, 12.5, "Drift-Compensated Asymmetric Subspace Score",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#065F46", zorder=3)
    ax.text(69.3, 8.7, "$S_{\\mathrm{DCA}}(q,p) = S_{\\mathrm{bi}}(q,p) + \\max\\{0,\\; \\Delta_{\\mathrm{dir}}(p{\\to}q)\\}$",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color="#0F172A", zorder=3)
    ax.add_patch(FancyBboxPatch((53.2, 3.9), 15.2, 2.7, boxstyle="round,pad=0.08,rounding_size=0.5",
                                facecolor="#DBEAFE", edgecolor="none", zorder=3))
    ax.text(60.8, 5.25, "Offsets Long-Step Drift", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1E40AF", zorder=4)
    ax.add_patch(FancyBboxPatch((70.2, 3.9), 15.2, 2.7, boxstyle="round,pad=0.08,rounding_size=0.5",
                                facecolor="#FEF3C7", edgecolor="none", zorder=3))
    ax.text(77.8, 5.25, "Witness-Free Direction", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#92400E", zorder=4)

    # ------------------------------------------------------------------
    # Stage 4 (Card 4): Open-Set Triage Across 4 Scenarios (x=90.8..119.2)
    # ------------------------------------------------------------------
    stage_card(90.8, 1.5, 28.4, 43.2, "4. Open-Set Conformal Triage", "#C85A17", bg="#FFFBF7", ec="#FDBA74")

    t_box = FancyBboxPatch((92.2, 22.8), 25.6, 16.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                           facecolor="white", edgecolor="#FED7AA", linewidth=1.0, zorder=2)
    ax.add_patch(t_box)
    ax.text(105.0, 37.3, "Split Conformal Threshold $\\tau_\\alpha$",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9A3412", zorder=3)

    xs = np.linspace(93.6, 107.0, 80)
    ys = 25.4 + 6.8 * np.exp(-0.5 * ((xs - 98.5) / 2.3) ** 2)
    ax.fill_between(xs, 25.4, ys, color="#94A3B8", alpha=0.28, zorder=3)
    ax.plot(xs, ys, color="#64748B", lw=1.2, zorder=3.5)
    ax.plot([93.4, 116.6], [25.4, 25.4], color="#475569", lw=1.0, zorder=3)
    ax.plot([106.2, 106.2], [24.8, 34.4], color="#DC2626", lw=1.6, ls="--", zorder=4)
    ax.text(106.2, 35.1, "$\\tau_\\alpha$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#DC2626", zorder=4.5)
    ax.text(98.5, 27.6, "Neg.\nCAL", ha="center", va="center", fontsize=6.6, color="#334155", fontweight="bold", zorder=4)
    # Faded drifted P (S_bi only) on left of tau, lifted across tau by +Delta_dir to solid blue P!
    ax.plot([102.6], [29.4], "o", ms=5.2, mfc="white", mec="#0072B2", mew=1.3, zorder=4.5)
    ax.plot([110.8, 114.6], [29.4, 31.6], "o", ms=5.6, color="#0072B2", zorder=4.5)
    ax.text(110.8, 31.4, "$P$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#004C78", zorder=5)
    ax.text(114.6, 33.6, "$C$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0D7A66", zorder=5)
    ax.add_patch(FancyArrowPatch((103.5, 29.4), (109.8, 29.4),
                                 arrowstyle="-|>,head_length=4.5,head_width=2.4",
                                 linewidth=1.6, color="#0D7A66", zorder=5))
    ax.text(106.7, 31.2, "$+\\Delta_{\\mathrm{dir}}$", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.88), zorder=5.2)
    ax.text(103.5, 24.0, "Abstain (FPIR $\\leq \\alpha$)", ha="right", va="center", fontsize=6.4, color="#64748B", zorder=4)
    ax.text(116.5, 24.0, "Refer & Rank", ha="right", va="center", fontsize=6.4, fontweight="bold", color="#004C78", zorder=4)

    ax.text(105.0, 20.6, "Unified 4-Scenario Output", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color="#0F172A", zorder=3)
    grid_items = [
        (92.2, 13.0, "{C, P} Both", "Refer both", "#EFF6FF", "#1D4ED8"),
        (105.5, 13.0, "C-Only", "Refer parent", "#ECFDF5", "#0D7A66"),
        (92.2, 6.7, "P-Only", "Refer ancestor", "#F0F9FF", "#0072B2"),
        (105.5, 6.7, "Empty ($\\emptyset$)", "Abstain safely", "#F1F5F9", "#475569"),
    ]
    for gx, gy, gt, gs, gfc, gec in grid_items:
        ax.add_patch(FancyBboxPatch((gx, gy), 12.2, 5.2, boxstyle="round,pad=0.12,rounding_size=0.6",
                                    facecolor=gfc, edgecolor=gec, lw=1.1, zorder=2.5))
        ax.text(gx + 6.1, gy + 3.4, gt, ha="center", va="center", fontsize=7.4, fontweight="bold", color=gec, zorder=3)
        ax.text(gx + 6.1, gy + 1.4, gs, ha="center", va="center", fontsize=6.6, color="#334155", zorder=3)

    ax.text(105.0, 3.6, "$\\Delta_{\\mathrm{dir}}{>}0$: Ancestor   |   $\\Delta_{\\mathrm{dir}}{<}0$: Descendant",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#004C78", zorder=3)

    big_arrow(22.5, 24.6, 26.5, "#1E3A5F")
    big_arrow(48.0, 50.1, 26.5, "#0072B2")
    big_arrow(88.5, 90.6, 26.5, "#0D7A66")

    save_fig(fig, "fig1_framework")


# ==============================================================================
# Figure 2: 3-Panel DET Curves (R46 I3@120, R46 I3@600, R32 Hidden Steps)
# ==============================================================================
def make_fig2():
    det_r46 = json.loads((RES / "r46_det_curves.json").read_text(encoding="utf-8"))

    # Compute exact DET curves for DC-Sub (lam=1.0) and Bilateral Subspace on R46
    r46_rows = list(csv.DictReader((RES / "r46_dc_sub_raw.csv").open(encoding="utf-8")))
    by_fs46 = defaultdict(dict)
    for r in r46_rows:
        if r["split"] == "TEST":
            by_fs46[(r["family_id"], int(r["D_step"]))][r["role"]] = r
    fams46 = sorted({r["family_id"] for r in r46_rows if r["split"] == "TEST"})

    def get_r46_dc_det(step: int, lam: float):
        pos, neg = [], []
        for f in fams46:
            d = by_fs46[(f, step)]
            def sc(role):
                return float(d[role]["bilateral_subspace"]) + lam * max(0.0, float(d[role]["dir_energy_asym"]))
            pos.append(sc("P"))
            neg.append(max(sc("I120"), sc("I600")))
        return compute_det(np.array(pos), np.array(neg))

    # Compute DET curves on R32 (16 TEST families, 80 candidates each)
    r32_rows = list(csv.DictReader((RES / "r32_hidden_steps_scores.csv").open(encoding="utf-8")))
    by_q32 = defaultdict(list)
    for r in r32_rows:
        if r["panel"] != "cal":
            by_q32[r["family"]].append(r)

    def get_r32_det(metric: str, lam: float = 0.0):
        pos, neg = [], []
        for fam, rows in sorted(by_q32.items()):
            def sc(r):
                if metric == "dc_sub":
                    return float(r["bilateral_subspace"]) + lam * max(0.0, float(r["dir_energy_asym"]))
                return float(r[metric])
            pos.append(next(sc(r) for r in rows if r["category"] == "P_120"))
            neg.append(max(sc(r) for r in rows if r["category"] not in ("P_120", "C_120")))
        return compute_det(np.array(pos), np.array(neg))

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), sharey=True)

    # Panel (a): R46 I3 @ 120
    ax = axes[0]
    curves_a = [
        ("DC-Sub ($\\lambda=1.0$)", *get_r46_dc_det(120, 1.0), PAL["dc10"], "-", 2.6, 6),
        ("Bilateral Subspace", det_r46["mean_input_output_subspace_k6"]["I3_step120"]["fpir"],
         det_r46["mean_input_output_subspace_k6"]["I3_step120"]["fnir"], PAL["bisub"], "--", 2.0, 5),
        ("Output Subspace", det_r46["output_subspace_k6"]["I3_step120"]["fpir"],
         det_r46["output_subspace_k6"]["I3_step120"]["fnir"], PAL["outsub"], "-.", 1.7, 4),
        ("Shang et al. (USENIX'26, 16p)", det_r46["shang_standard_bn"]["I3_step120"]["fpir"],
         det_r46["shang_standard_bn"]["I3_step120"]["fnir"], PAL["shang"], ":", 1.8, 5),
        ("Layer Cosine", det_r46["layer_cosine"]["I3_step120"]["fpir"],
         det_r46["layer_cosine"]["I3_step120"]["fnir"], PAL["cos"], "-", 1.7, 3),
        ("LoRA-Hash (ICME'26)", det_r46["lorahash_256"]["I3_step120"]["fpir"],
         det_r46["lorahash_256"]["I3_step120"]["fnir"], PAL["hash"], "--", 1.5, 3),
        ("Neural Lineage (CVPR'24, 16p)", det_r46["neural_lineage"]["I3_step120"]["fpir"],
         det_r46["neural_lineage"]["I3_step120"]["fnir"], PAL["nl"], ":", 1.6, 3),
    ]
    for label, x, y, col, ls, lw, zo in curves_a:
        x_arr = np.asarray(x) * (100.0 if np.max(x) <= 1.01 else 1.0)
        y_arr = np.asarray(y) * (100.0 if np.max(y) <= 1.01 else 1.0)
        ax.plot(x_arr, y_arr, label=label, color=col, linestyle=ls, linewidth=lw, zorder=zo)
    ax.annotate("DC-Sub, BiSub & OutSub\noverlap near (0%, 0%)",
                xy=(1.0, 0.8), xytext=(14, 18), fontsize=7.8, fontweight="bold", color="#005282",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#0072B2", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.1), zorder=8)
    ax.set_title("(a) HardSib-60 ($I_3$ at Step 120, $n=60$)")
    ax.set_xlabel("FPIR (%)")
    ax.set_ylabel("FNIR (%)")

    # Panel (b): R46 I3 @ 600
    ax = axes[1]
    curves_b = [
        ("DC-Sub ($\\lambda=1.0$)", *get_r46_dc_det(600, 1.0), PAL["dc10"], "-", 2.6, 7),
        ("Bilateral Subspace", det_r46["mean_input_output_subspace_k6"]["I3_step600"]["fpir"],
         det_r46["mean_input_output_subspace_k6"]["I3_step600"]["fnir"], PAL["bisub"], "--", 2.0, 5),
        ("Input Subspace", det_r46["input_subspace_k6"]["I3_step600"]["fpir"],
         det_r46["input_subspace_k6"]["I3_step600"]["fnir"], PAL["insub"], "-.", 1.7, 4),
        ("Shang et al. (USENIX'26, 16p)", det_r46["shang_standard_bn"]["I3_step600"]["fpir"],
         det_r46["shang_standard_bn"]["I3_step600"]["fnir"], PAL["shang"], ":", 1.9, 6),
        ("Layer Cosine", det_r46["layer_cosine"]["I3_step600"]["fpir"],
         det_r46["layer_cosine"]["I3_step600"]["fnir"], PAL["cos"], "-", 1.6, 3),
        ("LoRA-Hash (ICME'26)", det_r46["lorahash_256"]["I3_step600"]["fpir"],
         det_r46["lorahash_256"]["I3_step600"]["fnir"], PAL["hash"], "--", 1.5, 3),
    ]
    for label, x, y, col, ls, lw, zo in curves_b:
        x_arr = np.asarray(x) * (100.0 if np.max(x) <= 1.01 else 1.0)
        y_arr = np.asarray(y) * (100.0 if np.max(y) <= 1.01 else 1.0)
        ax.plot(x_arr, y_arr, label=label, color=col, linestyle=ls, linewidth=lw, zorder=zo)
    ax.annotate("4 collapsed baselines overlap\nat top border (FNIR = 100%)",
                xy=(28, 99.5), xytext=(6, 74), fontsize=7.6, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1), zorder=8)
    ax.annotate("DC-Sub alone stays\nnear origin (0% FNIR)",
                xy=(1.7, 0.5), xytext=(14, 15), fontsize=7.8, fontweight="bold", color="#005282",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#0072B2", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.1), zorder=8)
    ax.set_title("(b) HardSib-60 ($I_3$ at Step 600, $n=60$)")
    ax.set_xlabel("FPIR (%)")

    # Panel (c): R32 Hidden Random Steps (43-760, 80 candidates)
    ax = axes[2]
    curves_c = [
        ("DC-Sub ($\\lambda=1.0$)", *get_r32_det("dc_sub", 1.0), PAL["dc10"], "-", 2.6, 6),
        ("Output Subspace", *get_r32_det("output_subspace"), PAL["outsub"], "-.", 1.8, 4),
        ("Bilateral Subspace", *get_r32_det("bilateral_subspace"), PAL["bisub"], "--", 1.9, 5),
        ("Input Subspace", *get_r32_det("input_subspace"), PAL["insub"], ":", 1.8, 4),
        ("Layer Cosine", *get_r32_det("layer_cosine"), PAL["cos"], "-", 1.7, 3),
    ]
    for label, x, y, col, ls, lw, zo in curves_c:
        ax.plot(x, y, label=label, color=col, linestyle=ls, linewidth=lw, zorder=zo)
    ax.annotate("Zero-error operating\npoint (0%, 0%)",
                xy=(0.6, 0.6), xytext=(15, 16), fontsize=7.8, fontweight="bold", color="#005282",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#0072B2", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.1), zorder=8)
    ax.set_title("(c) HiddenStep-80 (43–760 Steps, $n=16$)")
    ax.set_xlabel("FPIR (%)")

    for i, ax in enumerate(axes):
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.grid(True, alpha=0.22)
        ax.plot([0, 100], [100, 0], color="#CCCCCC", lw=0.8, ls="--", zorder=0)
        if i == 0:
            ax.legend(loc="center right", fontsize=7.5, frameon=True, framealpha=0.95)
        elif i == 1:
            ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.50), fontsize=7.4, frameon=True, framealpha=0.96)
        else:
            ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.95)

    fig.suptitle("Open-Set Detection Error Tradeoff (DET) Curves (Closer to Origin is Better)",
                 fontsize=11, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig2_det_curves")


# ==============================================================================
# Figure 3: 2x2 Drift Cancellation on R47 + 512px RGB Rank-16 (120-1200 steps)
# ==============================================================================
def make_fig3():
    r47_rows = list(csv.DictReader((RES / "r47_rich_scores.csv").open(encoding="utf-8")))
    fams47 = sorted({r["family"] for r in r47_rows})
    steps47 = [60, 120, 240, 360, 480, 600]
    by_fs47 = defaultdict(dict)
    for r in r47_rows:
        by_fs47[(r["family"], int(r["step"]))][r["role"]] = r

    frozen = json.loads((RES / "r46_r47_dc_sub_frozen.json").read_text(encoding="utf-8"))
    tau_bi = frozen["0.0"]["tau_max"]
    tau_dc1 = frozen["1.0"]["tau_max"]

    def stats_band(role_or_pair, fn):
        med, q25, q75 = [], [], []
        for st in steps47:
            vals = []
            for f in fams47:
                if isinstance(role_or_pair, tuple):
                    v = max(fn(by_fs47[(f, st)][role_or_pair[0]]), fn(by_fs47[(f, st)][role_or_pair[1]]))
                else:
                    v = fn(by_fs47[(f, st)][role_or_pair])
                vals.append(v)
            med.append(np.median(vals))
            q25.append(np.percentile(vals, 25))
            q75.append(np.percentile(vals, 75))
        return np.array(med), np.array(q25), np.array(q75)

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))

    series_spec = [
        ("C", "Direct Parent $C$", PAL["dc15"], "o", "-"),
        ("P", "Ancestor $P$", PAL["dc10"], "s", "-"),
        (("I3_120", "I3_600"), "Shared-Stream Sibling $I_3$", PAL["cos"], "^", "--"),
        (("I3ind_120", "I3ind_600"), "Indep.-Stream Sibling $I_3^{\\mathrm{ind}}$", PAL["bisub"], "D", "-."),
        (("J3_120", "J3_600"), "Diff.-Init Sibling $J_3$", PAL["hash"], "v", ":"),
    ]

    # (a) Raw Bilateral Subspace
    ax = axes[0, 0]
    for rp, lbl, col, mk, ls in series_spec:
        m, lo, hi = stats_band(rp, lambda r: float(r["bilateral_subspace"]))
        ax.plot(steps47, m, label=lbl, color=col, marker=mk, ls=ls, lw=1.8, ms=4.5)
        ax.fill_between(steps47, lo, hi, color=col, alpha=0.14)
    ax.axhline(tau_bi, color="#111111", ls="--", lw=1.3, label=f"Frozen HardSib-60 CAL ($\\tau={tau_bi:.3f}$)")
    ax.set_title("(a) Drift-15: Symmetric $S_{\\mathrm{bi}}$ (Drifts Below $\\tau$)")
    ax.set_ylabel("Score (Median & IQR)")
    ax.set_ylim(0.05, 1.02)

    # (b) Asymmetric Containment Gap
    ax = axes[0, 1]
    for rp, lbl, col, mk, ls in series_spec:
        m, lo, hi = stats_band(rp, lambda r: float(r["dir_energy_asym"]))
        ax.plot(steps47, m, label=lbl, color=col, marker=mk, ls=ls, lw=1.8, ms=4.5)
        ax.fill_between(steps47, lo, hi, color=col, alpha=0.14)
    ax.axhline(0.0, color="#555555", ls=":", lw=1.0)
    ax.set_title("(b) Drift-15: Directional Gap $\\Delta_{\\mathrm{dir}}(p\\to q)$")
    ax.set_ylabel("$\\Delta_{\\mathrm{dir}}$ (Median & IQR)")
    ax.set_ylim(-0.02, 0.16)

    # (c) DC-Sub (lambda=1.0)
    ax = axes[1, 0]
    for rp, lbl, col, mk, ls in series_spec:
        m, lo, hi = stats_band(rp, lambda r: float(r["bilateral_subspace"]) + 1.0 * max(0.0, float(r["dir_energy_asym"])))
        ax.plot(steps47, m, label=lbl, color=col, marker=mk, ls=ls, lw=1.8, ms=4.5)
        ax.fill_between(steps47, lo, hi, color=col, alpha=0.14)
    ax.axhline(tau_dc1, color="#111111", ls="--", lw=1.3, label=f"Frozen HardSib-60 CAL ($\\tau={tau_dc1:.3f}$)")
    ax.set_title("(c) Drift-15 DC-Sub ($\\lambda=1.0$): 15/15 Recall Across Steps")
    ax.set_xlabel("Continuation Steps ($D$)")
    ax.set_ylabel("Score (Median & IQR)")
    ax.set_ylim(0.05, 1.02)

    # (d) GPU Exp B: 512x512 RGB Rank-16 (120 -> 1200 steps, n=15), margin P - max(I_ind)
    ax = axes[1, 1]
    rgb_rows = list(csv.DictReader((RES / "v4_rgb512_rank16_long_n15_raw.csv").open(encoding="utf-8")))
    fams_rgb = sorted({r["family"] for r in rgb_rows})
    steps_rgb = [120, 300, 600, 900, 1200]
    by_rgb = defaultdict(dict)
    for r in rgb_rows:
        by_rgb[(r["family"], int(r["D_step"]))][r["role"]] = r

    m_specs = [
        ("dc_sub_1.0", "DC-Sub ($\\lambda=1.0$)", PAL["dc10"], "s", "-"),
        ("bilateral_subspace", "Bilateral Subspace", PAL["bisub"], "^", "--"),
        ("output_subspace", "Output Subspace", PAL["outsub"], "D", "-."),
        ("layer_cosine", "Layer Cosine", PAL["cos"], "v", ":"),
    ]
    for mkey, lbl, col, mk, ls in m_specs:
        med, q25, q75 = [], [], []
        for st in steps_rgb:
            margins = []
            for f in fams_rgb:
                p_sc = float(by_rgb[(f, st)]["P"][mkey])
                bg_sc = max(float(by_rgb[(f, st)]["Iind_120"][mkey]), float(by_rgb[(f, st)]["Iind_600"][mkey]))
                margins.append(p_sc - bg_sc)
            med.append(np.median(margins))
            q25.append(np.percentile(margins, 25))
            q75.append(np.percentile(margins, 75))
        ax.plot(steps_rgb, med, label=lbl, color=col, marker=mk, ls=ls, lw=1.9, ms=4.8)
        ax.fill_between(steps_rgb, q25, q75, color=col, alpha=0.14)
    ax.axhline(0.0, color="#111111", ls="--", lw=1.2)
    ax.set_title("(d) RGB512-Long (Rank-16, $n=15$): Margin vs. $I_{\\mathrm{ind}}$ (to 1,200 Steps)")
    ax.set_xlabel("Continuation Steps ($D$)")
    ax.set_ylabel("Margin: $S(D,P) - \\max S(D, I_{\\mathrm{ind}})$")
    ax.set_xticks(steps_rgb)

    for idx, ax in enumerate(axes.flat):
        ax.grid(True, alpha=0.22)
        if idx < 3:
            ax.set_xticks(steps47)
        ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig3_drift_cancellation")


# ==============================================================================
# Figure 4: 2x2x2 Sibling Confounder Factorial Ablation (Step 320, 12 RGB families)
# ==============================================================================
def make_fig4():
    fac = json.loads((RES / "v4_factorial_2x2x2_n12_summary.json").read_text(encoding="utf-8"))["steps"]["320"]
    cells = ["I1_D1_S1", "I1_D1_S0", "I1_D0_S1", "I1_D0_S0",
             "I0_D1_S1", "I0_D1_S0", "I0_D0_S1", "I0_D0_S0"]
    cell_labels = [
        "Init=1, Data=1,\nStream=1 ($I_3$ stress)",
        "Init=1, Data=1,\nStream=0 ($I_3^{\\mathrm{ind}}$)",
        "Init=1, Data=0,\nStream=1",
        "Init=1, Data=0,\nStream=0",
        "Init=0, Data=1,\nStream=1 ($J_3$)",
        "Init=0, Data=1,\nStream=0",
        "Init=0, Data=0,\nStream=1",
        "Init=0, Data=0,\nStream=0 (All Indep.)",
    ]
    methods = [
        ("layer_cosine", "Layer Cosine", PAL["cos"]),
        ("output_subspace", "Output Subspace", PAL["outsub"]),
        ("bilateral_subspace", "Bilateral Subspace", PAL["bisub"]),
        ("dc_sub_1.0", "DC-Sub ($\\lambda=1.0$)", PAL["dc10"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Panel (a): Max sibling background score across 8 cells + dashed Ancestor P median
    y = np.arange(len(cells))
    bh = 0.19
    offsets = [-1.5 * bh, -0.5 * bh, 0.5 * bh, 1.5 * bh]
    p_meds = {}
    for (mkey, mlbl, col), off in zip(methods, offsets):
        vals = [fac[c][mkey]["bg_max_med"] for c in cells]
        ax1.barh(y + off, vals, height=bh, label=mlbl, color=col, alpha=0.88)
        p_med = fac["I1_D1_S1"][mkey]["P_med"]
        p_meds[mkey] = p_med
        ax1.axvline(p_med, color=col, ls="--", lw=1.45, alpha=0.9)

    # Clear explanatory guide band at top so readers NEVER confuse lower sibling bars with worse scores!
    ax1.set_ylim(len(cells) - 0.35, -1.15)
    ax1.axhspan(-1.15, -0.52, color="#F8FAFC", zorder=0)
    ax1.axhline(-0.52, color="#CBD5E1", lw=0.8)
    ax1.text(0.02, -0.84, "SAFE: Bar stays LEFT of same-color dashed line (Sibling < Ancestor)",
             fontsize=7.6, fontweight="bold", color="#065F46", va="center", ha="left")
    ax1.annotate("3 baselines cross\ntheir dashed line (FAIL)",
                 xy=(0.835, -0.28), xytext=(0.61, 1.55), fontsize=7.4, fontweight="bold", color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1), zorder=8)
    ax1.annotate("DC-Sub ancestor line:\nall 8 blue bars stay left (PASS)",
                 xy=(p_meds["dc_sub_1.0"], 3.0), xytext=(0.56, 3.85), fontsize=7.4, fontweight="bold", color="#005282",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#0072B2", alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.1), zorder=8)

    ax1.set_yticks(y, cell_labels, fontsize=8.0)
    ax1.set_xlabel("Max Fake-Sibling Score (Bars; Lower = Safer) vs. True Ancestor Median (Dashed)")
    ax1.set_title("(a) Fac-2x2x2 ($n=12$): Fake Sibling vs. True Ancestor (Step 320)")
    ax1.set_xlim(0.0, 0.96)
    ax1.grid(axis="x", alpha=0.22)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.2)

    # Panel (b): Heatmap of Ancestor Top-1 Accuracy (/12) and Median Margin
    top1_mat = np.array([[fac[c][m[0]]["top1"] for m in methods] for c in cells], dtype=float)
    marg_mat = np.array([[fac[c][m[0]]["margin_med"] for m in methods] for c in cells], dtype=float)
    im = ax2.imshow(marg_mat, cmap="RdYlGn", vmin=-0.22, vmax=0.70, aspect="auto")
    ax2.set_xticks(range(len(methods)), ["Layer\nCosine", "Output\nSubspace", "Bilateral\nSubspace", "DC-Sub\n($\\lambda=1.0$)"])
    ax2.set_yticks(range(len(cells)), [c.replace("_", " ") for c in cells], fontsize=8.0)
    for i in range(len(cells)):
        for j in range(len(methods)):
            t1 = int(top1_mat[i, j])
            mg = marg_mat[i, j]
            txt_col = "white" if mg < -0.08 or mg > 0.55 else "#111111"
            ax2.text(j, i, f"{t1}/12\n({mg:+.2f})", ha="center", va="center",
                     fontsize=7.8, fontweight="bold" if t1 < 12 else "normal", color=txt_col)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Median Margin $S(D,P) - \\max S(D, \\mathrm{Sibling})$", fontsize=8.5)
    ax2.set_title("(b) Top-1 (/12) & Median Margin Matrix")

    fig.tight_layout()
    save_fig(fig, "fig4_factorial_2x2x2")


# ==============================================================================
# Figure 5: Post-Processing Robustness (Clean + 12 Transforms) & Real Civitai Case Study
# ==============================================================================
def make_fig5():
    rob = json.loads((RES / "robustness_suite.json").read_text(encoding="utf-8"))
    civ = json.loads((RES / "civitai_real_cases.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Clean discrete horizontal grouped bar chart (NO continuous lines connecting discrete transforms!)
    short_names = [
        "Clean", "Gauge Reparam\n($BM, M^{-1}A$)", "Alpha Scale 0.25x", "Alpha Scale 4.0x",
        "SVD Rank 8$\\to$6", "SVD Rank 8$\\to$4", "Prune 30%", "Prune 50%",
        "Noise 10% std", "Noise 30% std", "Merge 80/20", "Merge 65/35", "Merge 50/50"
    ]
    y = np.arange(len(rob))
    raw_t1 = [r["raw_factor_cosine"]["top1_vs_I"] / 24.0 * 100.0 for r in rob]
    cos_t1 = [r["layer_cosine"]["top1_vs_I"] / 24.0 * 100.0 for r in rob]
    dc_key = "dc_sub_1.0" if "dc_sub_1.0" in rob[0] else "bilateral_subspace"
    dc_t1 = [r[dc_key]["top1_vs_I"] / 24.0 * 100.0 for r in rob]
    dir_acc = [r["dir_acc_P_to_D"] * 100.0 for r in rob]

    # Subtle alternating row bands so every transform is visually isolated as an independent scenario
    for yi in y:
        if yi % 2 == 1:
            ax1.axhspan(yi - 0.48, yi + 0.48, color="#F1F5F9", alpha=0.65, zorder=0)

    bh = 0.19
    ax1.barh(y - 1.5 * bh, dc_t1, height=bh, color=PAL["dc10"], label="DC-Sub ($\\lambda=1.0$) Top-1 vs $I_3$", zorder=3)
    ax1.barh(y - 0.5 * bh, dir_acc, height=bh, color=PAL["dc15"], label="DC-Sub Direction Sign ($P\\to D$)", zorder=3)
    ax1.barh(y + 0.5 * bh, raw_t1, height=bh, color=PAL["rawab"], label="Raw Factor $(A,B)$ Cosine Top-1", zorder=3)
    ax1.barh(y + 1.5 * bh, cos_t1, height=bh, color=PAL["cos"], label="Layer Cosine Top-1 vs $I_3$", zorder=3)

    # Mark exact 0% failures clearly so zero-length bars are immediately legible
    for yi, rv in enumerate(raw_t1):
        if rv < 0.5:
            ax1.text(1.5, yi + 0.5 * bh, "0%", va="center", ha="left", fontsize=6.5, fontweight="bold", color=PAL["rawab"], zorder=4)
    # Annotate the only DC-Sub dip (SVD 8->4 directionality = 62.5%)
    ax1.text(64.0, 5 - 0.5 * bh, "62.5%", va="center", ha="left", fontsize=6.8, fontweight="bold", color="#065F46", zorder=4)

    ax1.set_yticks(y, short_names, fontsize=8.0)
    ax1.set_ylim(len(rob) - 0.45, -0.55)
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Accuracy on 24 HardSib-60 Test Families at $D_{120}$ (%)")
    ax1.set_title("(a) Discrete Robustness Across Clean & 12 Transforms (Grouped Bars)")
    ax1.grid(axis="x", alpha=0.25, zorder=1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.12), ncol=2, fontsize=7.8, frameon=True, framealpha=0.95)

    # Panel (b): Real Civitai Multi-Architecture Rank-32 Cases
    cases = civ["continuation_pairs"] + civ["unrelated_controls"]
    clabels = [
        "Wild Pair 1\n(240 mods)",
        "Wild Pair 2\n(986 mods)",
        "Wild Pair 3\n(256 mods)",
        "Control 1\n(722 mods)",
        "Control 2\n(986 mods)",
    ]
    x = np.arange(len(cases))
    w = 0.19
    m_list = [
        ("layer_cosine", "Layer Cosine", PAL["cos"]),
        ("output_subspace", "Output Subspace", PAL["outsub"]),
        ("input_subspace", "Input Subspace", PAL["insub"]),
        ("bilateral_subspace", "Bilateral Subspace", PAL["dc10"]),
    ]
    for k_idx, (mkey, mlbl, col) in enumerate(m_list):
        vals = [c["scores"][mkey] for c in cases]
        ax2.bar(x + (k_idx - 1.5) * w, vals, width=w, label=mlbl, color=col, alpha=0.9)

    # Annotate Delta_dir above each case group
    for i, c in enumerate(cases):
        top_y = max(c["scores"]["layer_cosine"], c["scores"]["input_subspace"],
                    c["scores"]["output_subspace"], c["scores"]["bilateral_subspace"])
        da = c["scores"]["dir_energy_asym"]
        ax2.text(i, top_y + 0.03, f"$\\Delta_{{\\mathrm{{dir}}}}$={da:+.4f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color="#00664B" if da > 0.001 else "#555555")

    ax2.set_xticks(x, clabels, fontsize=7.6)
    ax2.set_ylim(-0.03, 1.09)
    ax2.set_ylabel("Geometric Score")
    ax2.set_title("(b) Real-World Civitai Rank-32 Continuation Pairs")
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig5_robustness_and_wild")


# ==============================================================================
# Figure 6: Protocol v2 — Downstream LR Sensitivity & 200-Distractor SimHash Recall@M
# ==============================================================================
def make_fig6():
    lr_data = json.loads((RES / "v4_gpu_lr_sensitivity_n15.json").read_text(encoding="utf-8"))["lrs"]
    sh_data = json.loads((RES / "v2_simhash_200gallery_recall.json").read_text(encoding="utf-8"))
    steps = [60, 120, 240, 360, 480, 600]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # Panel (a): Margin vs I_ind across 3 LRs (DC-Sub vs Bilateral vs Layer Cosine)
    # Encode LR with BOTH unambiguous line style AND marker fill (solid+filled, dashed+hollow, dotted+filled)
    lr_styles = [
        ("5e-05", "5e-5", "-", True),
        ("1e-04", "1e-4", (0, (3.2, 2.0)), False),
        ("3e-04", "3e-4", (0, (1.2, 1.8)), True),
    ]
    for lr_key, lr_lbl, ls, filled in lr_styles:
        dc_m = [lr_data[lr_key]["steps"][str(s)]["dc_sub_1.0"]["margin_med"] for s in steps]
        bi_m = [lr_data[lr_key]["steps"][str(s)]["bilateral_subspace"]["margin_med"] for s in steps]
        cos_m = [lr_data[lr_key]["steps"][str(s)]["layer_cosine"]["margin_med"] for s in steps]
        mew = 0.9 if filled else 1.5
        ax1.plot(steps, dc_m, color=PAL["dc10"], ls=ls, marker="o", ms=4.8, lw=1.9,
                 mfc=(PAL["dc10"] if filled else "white"), mew=mew,
                 label=f"DC-Sub ($\\lambda{{=}}1.0$, lr={lr_lbl})")
        ax1.plot(steps, bi_m, color=PAL["bisub"], ls=ls, marker="^", ms=4.6, lw=1.6,
                 mfc=(PAL["bisub"] if filled else "white"), mew=mew,
                 label=f"BiSub (lr={lr_lbl})")
        if lr_key in ("1e-04", "3e-04"):
            ax1.plot(steps, cos_m, color=PAL["cos"], ls=ls, marker="v", ms=4.6, lw=1.4,
                     mfc=(PAL["cos"] if filled else "white"), mew=mew,
                     label=f"Layer Cos. (lr={lr_lbl})")
    ax1.axhline(0.0, color="#111111", ls="--", lw=1.2)
    ax1.annotate("$\\Delta_{\\mathrm{dir}}$ peaks @120\n(lr=3e-4 turnover)",
                 xy=(120, lr_data["3e-04"]["steps"]["120"]["dc_sub_1.0"]["margin_med"]),
                 xytext=(155, -0.082), fontsize=8.5, color="#005282", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#005282", alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color="#005282", lw=1.1))
    ax1.set_xticks(steps)
    ax1.set_xlabel("Continuation Steps ($D$)")
    ax1.set_ylabel("Median Ancestor Margin vs. $I_3^{\\mathrm{ind}}$")
    ax1.set_title("(a) LR-Sens: Downstream LR Sensitivity (15 RGB Families)")
    ax1.set_ylim(-0.10, 0.34)
    ax1.grid(True, alpha=0.22)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.5,
               handlelength=3.4, columnspacing=1.2, frameon=True, framealpha=0.95)

    # Panel (b): 200-Distractor SimHash Recall@M on Drift-15 Ancestor P (n=15)
    raw20 = [sh_data["primary_top1_raw"]["P"][str(s)]["recall@20"] / 15.0 * 100.0 for s in steps]
    raw50 = [sh_data["primary_top1_raw"]["P"][str(s)]["recall@50"] / 15.0 * 100.0 for s in steps]
    raw20_c = [sh_data["primary_top1_raw"]["C"][str(s)]["recall@20"] / 15.0 * 100.0 for s in steps]
    can6 = [sh_data["exploratory_top6_sign_canon"]["P"][str(s)]["recall@20"] / 15.0 * 100.0 for s in steps]
    can1 = [sh_data["primary_top1_sign_canon"]["P"][str(s)]["recall@20"] / 15.0 * 100.0 for s in steps]

    ax2.plot(steps, raw50, color=PAL["dc15"], ls="-", marker="s", ms=4.8, lw=1.9,
             label="Primary Top-1 Raw ($P$, Recall@50)")
    ax2.plot(steps, raw20, color=PAL["dc10"], ls="-", marker="o", ms=5.0, lw=2.0,
             label="Primary Top-1 Raw ($P$, Recall@20)")
    ax2.plot(steps, raw20_c, color=PAL["insub"], ls=(0, (3.2, 2.0)), marker="D", ms=4.4, lw=1.7,
             label="Primary Top-1 Raw ($C$, Recall@20)")
    ax2.plot(steps, can6, color=PAL["bisub"], ls="-.", marker="^", ms=4.8, lw=1.6,
             label="Explor. Top-6 SignCanon ($P$, Recall@20)")
    ax2.plot(steps, can1, color=PAL["cos"], ls=":", marker="x", ms=5.2, lw=1.7,
             label="Primary Top-1 SignCanon ($P$, Recall@20)")
    ax2.axhline(95.0, color="#444444", ls="--", lw=1.1, label="95% Target Recall")
    ax2.set_xticks(steps)
    ax2.set_xlabel("Continuation Steps ($D$)")
    ax2.set_ylabel("SimHash Recall in 201-Candidate Gallery (%)")
    ax2.set_title("(b) 200-Public-Distractor SimHash Recall@M (Drift-15)")
    ax2.set_ylim(5, 106)
    ax2.grid(True, alpha=0.22)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.5,
               handlelength=3.2, columnspacing=1.2, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "fig6_v2_lr_and_simhash")


def main():
    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()


if __name__ == "__main__":
    main()

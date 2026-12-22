"""Drift-Compensated Asymmetric Subspace Screening (DC-Sub) & Split Conformal Calibration.

Standalone, training-free, weight-only reference implementation accompanying:
"Ranking Outlives Thresholds: Asymmetric Subspace Screening for LoRA Provenance under
Continued Fine-Tuning" (Jia Fan, Qilin Jing, Haocheng Wang, Chao Qi).

Core score for query adapter q against candidate upstream adapter p:
    S_DCA(q, p; lam) = S_bi(q, p) + lam * max(0, Delta_dir(p -> q))
where:
    S_bi(q, p)          = 0.5 * (S_out(q, p) + S_in(q, p))   [defensive max-rank top-K overlap, Eq. (2)]
    Delta_dir(p -> q)   = psi_bi(p -> q) - psi_bi(q -> p)    [directional energy containment gap, Eqs. (3)-(4)]

Default hyperparameters: K = ceil(0.75 * r) for homogeneous rank (K = r_min for mixed rank), lambda = 1.0.

Usage:
    # Verify Property 1 (gauge/scale invariance), antisymmetry, and unequal-rank Eq. (2) normalization:
    python dc_sub.py --self-test

    # Score two PEFT/Diffusers or Kohya LoRA .safetensors files (requires safetensors):
    python dc_sub.py --candidate parent.safetensors --query descendant.safetensors
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ModuleDecomp:
    """Gauge- and scale-invariant compact SVD representation for one LoRA module."""
    q_left: np.ndarray          # (d_out, k) top-k left singular vectors
    q_right: np.ndarray         # (d_in, k)  top-k right singular vectors
    q_left_full: np.ndarray     # (d_out, r) full left singular vectors
    q_right_full: np.ndarray    # (d_in, r)  full right singular vectors
    singular_values: np.ndarray # (r,)       singular values
    fro_norm_sq: float          # ||B A||_F^2
    k_eff: int                  # min(k, r)


def decompose_ab(a: np.ndarray, b: np.ndarray, k_sub: int = 6) -> ModuleDecomp:
    """Compute thin-QR + small (r x r) SVD of DeltaW = B @ A without materializing (d_out x d_in).

    Args:
        a: LoRA down-projection matrix of shape (r, d_in).
        b: LoRA up-projection matrix of shape (d_out, r).
        k_sub: Subspace rank k for top-k bilateral overlap and containment (default: 6).
    """
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    qa, ra = np.linalg.qr(a_f.T, mode="reduced")  # (d_in, r), (r, r)
    qb, rb = np.linalg.qr(b_f, mode="reduced")    # (d_out, r), (r, r)
    core = rb @ ra.T                              # (r, r), DeltaW = qb @ core @ qa.T
    u, s, vh = np.linalg.svd(core, full_matrices=False)

    # Effective numerical rank (singular values above relative numerical floor)
    tol = 1e-12 * (float(s[0]) if s.size > 0 else 0.0)
    r_eff = int(np.sum(s > tol))
    k_eff = min(k_sub, r_eff)
    ql_full = qb @ u
    qr_full = qa @ vh.T
    norm2 = float(np.sum(s ** 2))
    return ModuleDecomp(
        q_left=ql_full[:, :k_eff],
        q_right=qr_full[:, :k_eff],
        q_left_full=ql_full[:, :r_eff],
        q_right_full=qr_full[:, :r_eff],
        singular_values=s[:r_eff],
        fro_norm_sq=norm2,
        k_eff=k_eff,
    )


def load_lora_decomps(path: str | Path, k_sub: int = 6) -> Dict[str, ModuleDecomp]:
    """Load all matched LoRA (A, B) module pairs from a .safetensors checkpoint."""
    from safetensors import safe_open

    path = Path(path)
    decomps: Dict[str, ModuleDecomp] = {}
    with safe_open(str(path), framework="numpy") as f:
        keys = sorted(f.keys())
        pairs: list[Tuple[str, str, str]] = []
        for k in keys:
            if k.endswith(".lora_A.weight"):
                mod = k[: -len(".lora_A.weight")]
                b_key = f"{mod}.lora_B.weight"
                if b_key in keys:
                    pairs.append((mod, k, b_key))
            elif k.endswith(".lora_down.weight"):
                mod = k[: -len(".lora_down.weight")]
                b_key = f"{mod}.lora_up.weight"
                if b_key in keys:
                    pairs.append((mod, k, b_key))
        for mod, a_key, b_key in pairs:
            a = np.asarray(f.get_tensor(a_key), dtype=np.float64)
            b = np.asarray(f.get_tensor(b_key), dtype=np.float64)
            if a.ndim == 4:  # Conv2d 1x1 LoRA -> flatten spatial dims
                a = a.reshape(a.shape[0], -1)
                b = b.reshape(b.shape[0], -1)
            if a.ndim == 2 and b.ndim == 2:
                decomps[mod] = decompose_ab(a, b, k_sub=k_sub)
    if not decomps:
        raise ValueError(f"No supported LoRA (A/B or down/up) tensor pairs found in {path}")
    return decomps


def score_dc_sub(
    query_decomps: Mapping[str, ModuleDecomp],
    cand_decomps: Mapping[str, ModuleDecomp],
    lam: float = 1.0,
) -> Dict[str, float | int | str]:
    """Compute DC-Sub and component metrics for query q against candidate upstream adapter p."""
    shared = sorted(set(query_decomps.keys()) & set(cand_decomps.keys()))
    if not shared:
        raise ValueError("Query and candidate adapters share no common LoRA module names.")

    s_out = 0.0
    s_in = 0.0
    psi_p_in_q = 0.0
    psi_q_in_p = 0.0
    n_active = 0
    eps = 1e-30

    for mod in shared:
        dq = query_decomps[mod]
        dp = cand_decomps[mod]
        q_active = dq.fro_norm_sq > eps and dq.k_eff > 0
        p_active = dp.fro_norm_sq > eps and dp.k_eff > 0
        if not q_active and not p_active:
            continue  # Skip mutually zero modules (Section 3.3)
        n_active += 1
        if not q_active or not p_active:
            continue  # One-sided zero module contributes 0.0 to all terms

        # Defensive max-rank normalization keeping each adapter's own top-k_eff basis (Eq. 2)
        k_denom = float(max(dq.k_eff, dp.k_eff))
        ql_q, qr_q = dq.q_left, dq.q_right
        ql_p, qr_p = dp.q_left, dp.q_right

        ov_l = float(np.sum((ql_q.T @ ql_p) ** 2)) / k_denom
        ov_r = float(np.sum((qr_q.T @ qr_p) ** 2)) / k_denom
        s_out += ov_l
        s_in += ov_r

        # Bilateral containment of candidate p inside query q's own top-k_eff subspaces (Eq. 3):
        bi_pq = ((ql_q.T @ dp.q_left_full) * dp.singular_values[None, :]) @ (dp.q_right_full.T @ qr_q)
        psi_p_in_q += float(np.sum(bi_pq ** 2)) / max(dp.fro_norm_sq, eps)

        # Reverse bilateral containment of query q inside candidate p's own top-k_eff subspaces (Eq. 3):
        bi_qp = ((ql_p.T @ dq.q_left_full) * dq.singular_values[None, :]) @ (dq.q_right_full.T @ qr_p)
        psi_q_in_p += float(np.sum(bi_qp ** 2)) / max(dq.fro_norm_sq, eps)

    if n_active == 0:
        return {
            "n_shared_modules": len(shared),
            "n_active_modules": 0,
            "S_out": 0.0,
            "S_in": 0.0,
            "S_bi": 0.0,
            "psi_p_in_q": 0.0,
            "psi_q_in_p": 0.0,
            "Delta_dir": 0.0,
            "S_DCA": 0.0,
            "S_DC": 0.0,
            "predicted_direction": "candidate_not_upstream",
        }

    n = float(n_active)
    s_out /= n
    s_in /= n
    s_bi = 0.5 * (s_out + s_in)
    psi_p_in_q /= n
    psi_q_in_p /= n
    delta_dir = psi_p_in_q - psi_q_in_p
    s_dca = s_bi + lam * max(0.0, delta_dir)

    return {
        "n_shared_modules": len(shared),
        "n_active_modules": n_active,
        "S_out": s_out,
        "S_in": s_in,
        "S_bi": s_bi,
        "psi_p_in_q": psi_p_in_q,
        "psi_q_in_p": psi_q_in_p,
        "Delta_dir": delta_dir,
        "S_DCA": s_dca,
        "S_DC": s_dca,
        "predicted_direction": "candidate_is_ancestor" if delta_dir >= 0.0 else "candidate_not_upstream",
    }


def split_conformal_threshold(cal_neg_max: Sequence[float], alpha: float) -> Tuple[float, float]:
    """Finite-sample Split Conformal upper threshold guaranteeing E[FPIR] <= alpha_bound.

    Returns:
        (tau, alpha_bound) where alpha_bound = (n + 1 - rank) / (n + 1) and
        rank = min(n, max(1, ceil((1 - alpha) * (n + 1)))).
    """
    arr = np.sort(np.asarray(cal_neg_max, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("cal_neg_max must be non-empty.")
    rank = min(n, max(1, int(math.ceil((1.0 - alpha) * (n + 1)))))
    tau = float(arr[rank - 1])
    alpha_bound = float((n + 1 - rank) / (n + 1))
    return tau, alpha_bound


def _run_self_test() -> None:
    """Verify Property 1 (exact gauge & scalar invariance) and directional antisymmetry on synthetic LoRAs."""
    rng = np.random.default_rng(42)
    d_out, d_in, r = 64, 64, 8
    a_p = rng.standard_normal((r, d_in)) * 0.1
    b_p = rng.standard_normal((d_out, r)) * 0.1
    a_q = a_p + rng.standard_normal((r, d_in)) * 0.08
    b_q = b_p + rng.standard_normal((d_out, r)) * 0.08

    # Apply random invertible GL(r) gauge rewrite + arbitrary scalar rescaling to candidate p
    g_mat = rng.standard_normal((r, r)) + 3.0 * np.eye(r)
    g_inv = np.linalg.inv(g_mat)
    scale = 7.35
    a_p_rewritten = (g_inv @ a_p) * scale
    b_p_rewritten = (b_p @ g_mat) * (1.0 / 2.5)  # net scalar factor = scale / 2.5 != 1

    res_orig = score_dc_sub({"m0": decompose_ab(a_q, b_q)}, {"m0": decompose_ab(a_p, b_p)}, lam=1.0)
    res_rewr = score_dc_sub({"m0": decompose_ab(a_q, b_q)}, {"m0": decompose_ab(a_p_rewritten, b_p_rewritten)}, lam=1.0)

    diff_s_bi = abs(float(res_orig["S_bi"]) - float(res_rewr["S_bi"]))
    diff_dir = abs(float(res_orig["Delta_dir"]) - float(res_rewr["Delta_dir"]))
    diff_dc = abs(float(res_orig["S_DC"]) - float(res_rewr["S_DC"]))
    assert diff_s_bi < 1e-12, f"S_bi gauge invariance failed: {diff_s_bi}"
    assert diff_dir < 1e-12, f"Delta_dir gauge invariance failed: {diff_dir}"
    assert diff_dc < 1e-12, f"S_DC gauge invariance failed: {diff_dc}"

    # Verify antisymmetry of Delta_dir: Delta_dir(p->q) == -Delta_dir(q->p)
    res_rev = score_dc_sub({"m0": decompose_ab(a_p, b_p)}, {"m0": decompose_ab(a_q, b_q)}, lam=1.0)
    antisym_err = abs(float(res_orig["Delta_dir"]) + float(res_rev["Delta_dir"]))
    assert antisym_err < 1e-12, f"Delta_dir antisymmetry failed: {antisym_err}"

    # Verify defensive max-rank normalization (Eq. 2) on unequal-rank / truncated adapters:
    # A rank-4 subspace fully embedded inside a rank-6 candidate must score 4/6 (NOT 4/4 = 1.0).
    u_orth, _ = np.linalg.qr(rng.standard_normal((d_out, 6)))
    v_orth, _ = np.linalg.qr(rng.standard_normal((d_in, 6)))
    sv_6 = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    b_r6 = u_orth * sv_6[None, :]
    a_r6 = v_orth.T
    b_r4 = u_orth[:, :4] * sv_6[:4][None, :]
    a_r4 = v_orth[:, :4].T
    res_uneq = score_dc_sub(
        {"m0": decompose_ab(a_r4, b_r4, k_sub=6)},
        {"m0": decompose_ab(a_r6, b_r6, k_sub=6)},
        lam=1.0,
    )
    assert abs(float(res_uneq["S_out"]) - 4.0 / 6.0) < 1e-12, f"Unequal-rank Eq.(2) failed: {res_uneq['S_out']}"
    assert abs(float(res_uneq["S_in"]) - 4.0 / 6.0) < 1e-12, f"Unequal-rank Eq.(2) failed: {res_uneq['S_in']}"

    # Verify mutually-zero skipping and one-sided-zero handling
    z_a = np.zeros((4, d_in))
    z_b = np.zeros((d_out, 4))
    res_zero = score_dc_sub(
        {"m0": decompose_ab(a_r4, b_r4, k_sub=6), "m_zero": decompose_ab(z_a, z_b, k_sub=6)},
        {"m0": decompose_ab(a_r6, b_r6, k_sub=6), "m_zero": decompose_ab(z_a, z_b, k_sub=6)},
        lam=1.0,
    )
    assert res_zero["n_active_modules"] == 1 and abs(float(res_zero["S_bi"]) - 4.0 / 6.0) < 1e-12

    # Verify Split Conformal threshold (n_cal = 12 -> 1/13 = 7.69% exact family-level bound)
    tau, bound = split_conformal_threshold(np.linspace(0.1, 0.35, 12), alpha=0.05)
    assert abs(bound - 1.0 / 13.0) < 1e-12

    print("DC-Sub self-test PASSED:")
    print(f"  Property 1 (GL(r) gauge + scalar invariance): max |diff| = {max(diff_s_bi, diff_dir, diff_dc):.2e}")
    print(f"  Delta_dir antisymmetry check: |Delta(p->q) + Delta(q->p)| = {antisym_err:.2e}")
    print(f"  Unequal-rank Eq. (2) check (r=4 inside r=6, K=6): S_out={res_uneq['S_out']:.6f}, S_in={res_uneq['S_in']:.6f} (exact 4/6)")
    print(f"  Zero-module active filtering: n_active={res_zero['n_active_modules']} (skipped mutually zero)")
    print(f"  Split Conformal (n_cal=12, alpha=0.05): tau={tau:.4f}, exact finite-sample bound={bound*100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="DC-Sub weight-only LoRA provenance scorer")
    parser.add_argument("--candidate", type=str, help="Path to candidate upstream adapter (.safetensors)")
    parser.add_argument("--query", type=str, help="Path to query adapter (.safetensors)")
    parser.add_argument("--k", type=int, default=6, help="Top-k singular subspace rank (default: 6)")
    parser.add_argument("--lam", type=float, default=1.0, help="Drift compensation weight lambda (default: 1.0)")
    parser.add_argument("--self-test", action="store_true", help="Run mathematical invariance & conformal self-test")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    if not args.candidate or not args.query:
        parser.error("Provide both --candidate and --query, or run with --self-test.")

    dp = load_lora_decomps(args.candidate, k_sub=args.k)
    dq = load_lora_decomps(args.query, k_sub=args.k)
    res = score_dc_sub(dq, dp, lam=args.lam)
    for k, v in res.items():
        print(f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    main()

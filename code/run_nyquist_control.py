"""Causal control isolating the N=32 Nyquist-Adam harmonic-16 amplifier.

Tests two controls against baseline_32 (N=32) and nyquist_33 (N=33) at matched
3e5 budget, eta=0.10, trail_s=0.083, boot_every=40:
  - even_34: even BZ mesh N=34 (retains TRIM (pi, pi), no Nyquist blind spot).
  - frozen16_32: N=32 mesh with the two blind couplings (a_16, b_16) clamped to 0.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from mlpd import autonomous_np as anp


def run_control(kind: str, seed: int, budget: int, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"ctrl_{kind}_seed{seed}_budget{budget}")
    if kind == "even_34":
        res = anp.run_chern50_search(
            budget=budget, seed=seed, mode="dhat", N=34, H=16,
            init_mode="mass", ae_loss_type="fidelity",
            eta=0.10, trail_s=0.083, boot_every_blocks=40,
        )
    elif kind == "frozen16_32":
        orig_rep = anp.trail_repulsion_and_grad

        def masked_rep(theta, trail, w, s):
            val, grad = orig_rep(theta, trail, w, s)
            grad[15] = 0.0
            grad[31] = 0.0
            return val, grad

        # Also zero initial/bootstrap perturbations along blind indices (15, 31).
        orig_chern = anp.chern_exact_chebyshev
        anp.trail_repulsion_and_grad = masked_rep
        try:
            # Clamp a_16, b_16 in theta via wrapper on qwz_dhat_forward / vjp.
            orig_fwd = anp.qwz_dhat_forward
            orig_vjp = anp.qwz_dhat_vjp

            def clamped_fwd(th, tables, eps=1e-12):
                th = np.asarray(th, dtype=np.float64).copy()
                th[15] = 0.0
                th[31] = 0.0
                n = np.linalg.norm(th)
                if n > 0:
                    th /= n
                return orig_fwd(th, tables, eps=eps)

            def clamped_vjp(g, cache, tables):
                gt = orig_vjp(g, cache, tables)
                gt[15] = 0.0
                gt[31] = 0.0
                return gt

            def clamped_chern(th, H=16):
                th = np.asarray(th, dtype=np.float64).copy()
                th[15] = 0.0
                th[31] = 0.0
                n = np.linalg.norm(th)
                if n > 0:
                    th /= n
                return orig_chern(th, H)

            anp.qwz_dhat_forward = clamped_fwd
            anp.qwz_dhat_vjp = clamped_vjp
            anp.chern_exact_chebyshev = clamped_chern
            res = anp.run_chern50_search(
                budget=budget, seed=seed, mode="dhat", N=32, H=16,
                init_mode="mass", ae_loss_type="fidelity",
                eta=0.10, trail_s=0.083, boot_every_blocks=40,
            )
        finally:
            anp.trail_repulsion_and_grad = orig_rep
            anp.qwz_dhat_forward = orig_fwd
            anp.qwz_dhat_vjp = orig_vjp
            anp.chern_exact_chebyshev = orig_chern
    else:
        raise ValueError(f"unknown kind {kind!r}")

    summary = {
        "arm": f"ctrl_{kind}", "seed": seed, "budget": budget,
        "distinct_sectors": int(res["distinct_sectors"]),
        "c_min": int(res["c_min"]), "c_max": int(res["c_max"]),
        "a16_b16_rms": 0.0 if kind == "frozen16_32" else float(res["a16_b16_rms"]),
        "n_bootstraps": int(res["n_bootstraps"]),
        "wall_sec": float(res["wall_sec"]),
        "checkpoint_distinct": {str(k): int(v) for k, v in res["checkpoint_distinct"].items()},
    }
    tmp_npz = stem + ".npz.tmp"
    with open(tmp_npz, "wb") as fh:
        np.savez(fh, chern_trace=res["chern_trace"], theta_final=res["theta_final"])
    os.replace(tmp_npz, stem + ".npz")
    tmp_js = stem + ".json.tmp"
    with open(tmp_js, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_js, stem + ".json")
    print(f"ctrl_{kind} seed={seed} sec={summary['distinct_sectors']} C=[{summary['c_min']},{summary['c_max']}] a16={summary['a16_b16_rms']:.3f} wall={summary['wall_sec']:.1f}s")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True, choices=("even_34", "frozen16_32"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=300000)
    p.add_argument("--out-dir", default="data")
    args = p.parse_args()
    run_control(args.kind, args.seed, args.budget, args.out_dir)


if __name__ == "__main__":
    main()

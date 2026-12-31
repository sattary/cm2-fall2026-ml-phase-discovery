"""CLI runner for the Chern-50 arms.

Examples (from this directory)::

    python run_chern50.py --arm random --budget 300000 --seed 0
    python run_chern50.py --arm qgt_33 --budget 300000 --seed 0
    python run_chern50.py --arm ref1m
    python run_chern50.py --arm fhs_conv

Outputs are written atomically (``.tmp`` + ``os.replace``) as ``.npz`` +
``.json`` in ``--out-dir`` (default ``data/``) and skipped if present
unless ``--force``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from mlpd.autonomous_np import CHECKPOINTS, run_chern50_search
from mlpd.chern import chern_exact_chebyshev, chern_fhs

ARMS = (
    "random", "ref1m", "fhs_conv", "baseline_32", "nyquist_33",
    "nyquist_33_pert", "qgt_33", "hybrid_33", "recon_33", "qgt_tune",
)

# arm -> run_chern50_search kwargs (eta overridden by --eta when given)
SEARCH_ARMS = {
    "baseline_32": dict(mode="dhat", N=32, init_mode="mass", ae_loss_type="fidelity"),
    "nyquist_33": dict(mode="dhat", N=33, init_mode="mass", ae_loss_type="fidelity"),
    "nyquist_33_pert": dict(mode="dhat", N=33, init_mode="perturbed", ae_loss_type="fidelity"),
    "qgt_33": dict(mode="qgt", N=33, init_mode="perturbed", ae_loss_type="mse"),
    "hybrid_33": dict(mode="hybrid", N=33),
    "recon_33": dict(mode="recon", N=33, init_mode="perturbed"),
}


def _atomic_npz(path: str, **arrays) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _atomic_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def _skip(path: str, force: bool) -> bool:
    if os.path.exists(path) and not force:
        print(f"skip (exists, use --force): {path}")
        return True
    return False


def _checkpoint_stats(trace):
    distinct, counts = {}, {}
    wanted = {c for c in CHECKPOINTS if c <= len(trace)}
    if wanted:
        seen: Counter = Counter()
        for i, c in enumerate(trace, start=1):
            seen[int(c)] += 1
            if i in wanted:
                distinct[i] = len(seen)
                counts[i] = dict(seen)
    return distinct, counts


def _str_counts(counts: dict) -> dict:
    return {str(k): {str(s): int(n) for s, n in v.items()} for k, v in counts.items()}


def _random_thetas(rng: np.random.Generator, count: int, P: int = 50) -> np.ndarray:
    th = rng.standard_normal((count, P))
    return th / np.linalg.norm(th, axis=1, keepdims=True)


def _exact_trace(thetas: np.ndarray) -> np.ndarray:
    return np.asarray([chern_exact_chebyshev(th, 16)[0] for th in thetas], dtype=np.int16)


def run_random(args) -> dict:
    rng = np.random.default_rng(int(args.seed))
    trace = np.empty(int(args.budget), dtype=np.int16)
    t0 = time.perf_counter()
    chunk = 10_000
    for s in range(0, int(args.budget), chunk):
        e = min(int(args.budget), s + chunk)
        trace[s:e] = _exact_trace(_random_thetas(rng, e - s))
    wall = time.perf_counter() - t0
    distinct, counts = _checkpoint_stats(trace)
    final_counts = Counter(int(c) for c in trace)
    summary = {
        "arm": "random", "seed": int(args.seed), "budget": int(args.budget),
        "wall_sec": wall, "evals_per_sec": float(args.budget) / wall if wall > 0 else float("inf"),
        "distinct_sectors": len(final_counts),
        "sector_counts": {str(k): int(v) for k, v in sorted(final_counts.items())},
        "checkpoint_distinct": {str(k): int(v) for k, v in distinct.items()},
        "checkpoint_sector_counts": _str_counts(counts),
        "c_min": int(trace.min()) if trace.size else 0,
        "c_max": int(trace.max()) if trace.size else 0,
    }
    stem = os.path.join(args.out_dir, f"random_seed{args.seed}_budget{args.budget}")
    _atomic_npz(stem + ".npz", chern_trace=trace,
                checkpoints=np.asarray(sorted(distinct), dtype=np.int64),
                checkpoint_distinct=np.asarray([distinct[c] for c in sorted(distinct)], dtype=np.int64))
    _atomic_json(stem + ".json", summary)
    return summary


def run_ref1m(args) -> dict:
    total, seed = 1_000_000, 12345
    rng = np.random.default_rng(seed)
    counts: Counter = Counter()
    t0 = time.perf_counter()
    chunk = 10_000
    for s in range(0, total, chunk):
        e = min(total, s + chunk)
        counts.update(int(c) for c in _exact_trace(_random_thetas(rng, e - s)))
    wall = time.perf_counter() - t0
    sector_counts = {str(k): int(v) for k, v in sorted(counts.items())}
    summary = {
        "arm": "ref1m", "seed": seed, "total": total, "wall_sec": wall,
        "sector_counts": sector_counts,
        "sector_probs": {k: v / total for k, v in sector_counts.items()},
        "distinct_sectors": len(counts),
    }
    stem = os.path.join(args.out_dir, "ref1m_seed12345")
    _atomic_npz(stem + ".npz",
                sectors=np.asarray(sorted(counts), dtype=np.int64),
                sector_counts=np.asarray([counts[s] for s in sorted(counts)], dtype=np.int64),
                total=np.int64(total))
    _atomic_json(stem + ".json", summary)
    return summary


def run_fhs_conv(args) -> dict:
    Ns = [96, 192, 384, 768]
    npts = 500
    rng = np.random.default_rng(int(args.seed))
    thetas = _random_thetas(rng, npts)
    exact = np.empty(npts, dtype=np.int64)
    fhs = np.empty((npts, len(Ns)), dtype=np.int64)
    times_ms = np.empty((npts, len(Ns)), dtype=np.float64)
    for i, th in enumerate(thetas):
        exact[i], _ = chern_exact_chebyshev(th, 16)
        for j, N in enumerate(Ns):
            t0 = time.perf_counter()
            fhs[i, j] = chern_fhs(th, N, H=16)
            times_ms[i, j] = (time.perf_counter() - t0) * 1e3
    per_n = {
        str(N): {
            "agreement_rate": float(np.mean(fhs[:, j] == exact)),
            "mean_abs_err": float(np.mean(np.abs(fhs[:, j] - exact))),
            "mean_ms": float(np.mean(times_ms[:, j])),
        }
        for j, N in enumerate(Ns)
    }
    summary = {"arm": "fhs_conv", "seed": int(args.seed), "n_points": npts, "Ns": Ns, "per_N": per_n}
    stem = os.path.join(args.out_dir, f"fhs_conv_seed{args.seed}")
    _atomic_npz(stem + ".npz", exact_C=exact, fhs_C=fhs, times_ms=times_ms, Ns=np.asarray(Ns))
    _atomic_json(stem + ".json", summary)
    return summary


def _search_summary(arm: str, args, res: dict) -> dict:
    trace = res["chern_trace"]
    wall = float(res["wall_sec"])
    return {
        "arm": arm, "seed": int(args.seed), "budget": int(args.budget),
        "mode": res["mode"], "N": SEARCH_ARMS[arm].get("N"),
        "init_mode": res["init_mode"], "ae_loss_type": res["ae_loss_type"],
        "eta": float(args.eta) if args.eta is not None else None,
        "evaluations": int(res["evaluations"]),
        "evals_per_sec": float(res["evaluations"]) / wall if wall > 0 else float("inf"),
        "wall_sec": wall, "n_bootstraps": int(res["n_bootstraps"]),
        "distinct_sectors": int(res["distinct_sectors"]),
        "a16_b16_rms": float(res["a16_b16_rms"]),
        "c_min": int(res["c_min"]), "c_max": int(res["c_max"]),
        "chern_final": int(res["chern_exact"]),
        "checkpoint_distinct": {str(k): int(v) for k, v in res["checkpoint_distinct"].items()},
        "checkpoint_sector_counts": _str_counts(res["checkpoint_sector_counts"]),
        "trace_len": int(len(trace)),
    }


def run_search_arm(arm: str, args) -> dict:
    kw = dict(SEARCH_ARMS[arm])
    if args.eta is not None:
        kw["eta"] = float(args.eta)
    if args.trail_s is not None:
        kw["trail_s"] = float(args.trail_s)
    if args.trail_w is not None:
        kw["trail_w"] = float(args.trail_w)
    if args.boot_every is not None:
        kw["boot_every_blocks"] = int(args.boot_every)
    kw["opt"] = str(args.opt)
    kw["project_sphere"] = not bool(args.no_project)
    res = run_chern50_search(budget=int(args.budget), seed=int(args.seed), H=16, **kw)
    summary = _search_summary(arm, args, res)
    stem = os.path.join(args.out_dir, f"{arm}_seed{args.seed}_budget{args.budget}")
    _atomic_npz(stem + ".npz", chern_trace=res["chern_trace"], theta_final=res["theta_final"],
                checkpoints=np.asarray(sorted(res["checkpoint_distinct"]), dtype=np.int64),
                checkpoint_distinct=np.asarray(
                    [res["checkpoint_distinct"][c] for c in sorted(res["checkpoint_distinct"])], dtype=np.int64))
    _atomic_json(stem + ".json", summary)
    return summary


def run_qgt_tune(args) -> dict:
    seed, budget, etas = 999, int(args.budget), [0.05, 0.10, 0.20]
    trail_s = 0.083 if args.trail_s is None else float(args.trail_s)
    boot_every = 40 if args.boot_every is None else int(args.boot_every)
    results = []
    for eta in etas:
        res = run_chern50_search(
            budget=budget, seed=seed, H=16, eta=eta,
            trail_s=trail_s, boot_every_blocks=boot_every,
            **SEARCH_ARMS["qgt_33"],
        )
        wall = float(res["wall_sec"])
        results.append({
            "eta": eta, "distinct_sectors": int(res["distinct_sectors"]),
            "a16_b16_rms": float(res["a16_b16_rms"]), "wall_sec": wall,
            "evals_per_sec": float(res["evaluations"]) / wall if wall > 0 else float("inf"),
            "n_bootstraps": int(res["n_bootstraps"]), "c_min": int(res["c_min"]), "c_max": int(res["c_max"]),
        })
        print(f"qgt_tune eta={eta}: distinct={res['distinct_sectors']} wall={wall:.1f}s")
    best = max(results, key=lambda r: r["distinct_sectors"])
    summary = {"arm": "qgt_tune", "seed": seed, "budget": budget, "etas": etas,
               "trail_s": trail_s, "boot_every": boot_every,
               "best_eta": best["eta"], "results": results}
    stem = os.path.join(args.out_dir, f"qgt_tune_seed{seed}_budget{budget}")
    _atomic_json(stem + ".json", summary)
    return summary


def _out_stem(arm: str, args) -> str:
    if arm == "ref1m":
        return os.path.join(args.out_dir, "ref1m_seed12345")
    if arm == "fhs_conv":
        return os.path.join(args.out_dir, f"fhs_conv_seed{args.seed}")
    if arm == "qgt_tune":
        return os.path.join(args.out_dir, "qgt_tune_seed999_budget30000")
    return os.path.join(args.out_dir, f"{arm}_seed{args.seed}_budget{args.budget}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Chern-50 runner (ml_phase_discovery)")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=300000)
    p.add_argument("--eta", type=float, default=None)
    p.add_argument("--trail-s", type=float, default=None)
    p.add_argument("--trail-w", type=float, default=None)
    p.add_argument("--boot-every", type=int, default=None)
    p.add_argument("--opt", choices=("adam", "sgd", "normgrad"), default="adam")
    p.add_argument("--no-project", action="store_true")
    p.add_argument("--out-dir", default="data")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    ext = ".json" if args.arm == "qgt_tune" else ".npz"
    if _skip(_out_stem(args.arm, args) + ext, args.force):
        return 0
    if args.arm == "random":
        summary = run_random(args)
    elif args.arm == "ref1m":
        summary = run_ref1m(args)
    elif args.arm == "fhs_conv":
        summary = run_fhs_conv(args)
    elif args.arm == "qgt_tune":
        summary = run_qgt_tune(args)
    else:
        summary = run_search_arm(args.arm, args)
    keys = ("seed", "budget", "evaluations", "wall_sec", "evals_per_sec",
            "n_bootstraps", "distinct_sectors", "best_eta")
    print(" ".join(f"{k}={summary[k]}" for k in keys if k in summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

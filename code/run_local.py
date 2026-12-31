"""Local runner for Suite 1 (exp1a/1b/1c).

Usage:
    python run_local.py [--out-dir DIR] [--force] [--only all|1a|1b|1c]

Each experiment writes ``<name>.npz`` + ``<name>.json`` atomically
(temp file in the same directory, then ``os.replace``).  Existing
outputs are skipped unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from mlpd.autonomous_np import MLPAutoencoderNP
from mlpd.baselines import (
    run_ae_anomaly,
    run_autonomous_qwz2d,
    run_autonomous_tfim,
    run_diffusion_maps,
    run_gp_active_qwz2d,
    run_learning_by_confusion,
    run_pca,
    run_prediction_based,
    run_supervised_qwz2d,
    run_supervised_tfim,
)
from mlpd.chern import chern_exact_chebyshev
from mlpd.qwz import (
    make_qwz_tables,
    qgt_from_dhat,
    qwz_dhat_forward,
    qwz_dhat_vjp,
    qwz_slice_theta,
)
from mlpd.tfim import tfim_epstein_adjoint, tfim_epstein_state, tfim_sparse_ops

warnings.simplefilter("ignore", ConvergenceWarning)

G_GRID = np.linspace(-2.0, -0.05, 60)
SEED = 0


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _save(out_dir: Path, name: str, arrays: dict, summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{name}.npz"
    js_path = out_dir / f"{name}.json"
    tmp_npz = out_dir / f".{name}.npz.tmp"
    tmp_js = out_dir / f".{name}.json.tmp"
    with open(tmp_npz, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp_npz, npz_path)
    tmp_js.write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_js, js_path)


def _skip(out_dir: Path, name: str, force: bool) -> bool:
    if not force and (out_dir / f"{name}.npz").exists() and (out_dir / f"{name}.json").exists():
        print(f"[skip] {name} exists (use --force to rerun)", flush=True)
        return True
    return False


# ---------------------------------------------------------------------------
# Dataset builders (also used for ground-truth diagnostics)
# ---------------------------------------------------------------------------

def _tfim_dataset(L: int, g_vals: np.ndarray):
    ops = tfim_sparse_ops(int(L))
    X, E0, gap_odd, gap_even, parity_me, g_gg = [], [], [], [], [], []
    for gv in g_vals:
        st = tfim_epstein_state(int(L), float(gv), ops=ops)
        X.append(st["psi0"])
        E0.append(st["E0"])
        gap_odd.append(st["gap_odd"])
        gap_even.append(st["gap_even"])
        parity_me.append(st["parity_forbidden"])
        g_gg.append(st["g_gg"])
    return ops, np.stack(X), {
        "E0": np.asarray(E0, dtype=np.float64),
        "gap_odd": np.asarray(gap_odd, dtype=np.float64),
        "gap_even": np.asarray(gap_even, dtype=np.float64),
        "parity_me": np.asarray(parity_me, dtype=np.float64),
        "g_gg": np.asarray(g_gg, dtype=np.float64),
    }


def _qwz_dataset(m_vals: np.ndarray, alpha_vals: np.ndarray, N: int = 16):
    tables = make_qwz_tables(int(N), H=2)
    M, A = np.meshgrid(m_vals, alpha_vals, indexing="ij")
    X, C = [], []
    for mv, av in zip(M.ravel(), A.ravel()):
        th = qwz_slice_theta(float(mv), float(av), H=2)
        dhat, _ = qwz_dhat_forward(th, tables)
        X.append(dhat.ravel())
        C.append(int(chern_exact_chebyshev(th, 2)[0]))
    return M, A, np.stack(X), np.asarray(C, dtype=int)


# ---------------------------------------------------------------------------
# exp1a — TFIM Epstein scaling (+ autonomous TFIM trajectories)
# ---------------------------------------------------------------------------

def exp1a_tfim_epstein(out_dir: Path, force: bool) -> None:
    name = "exp1a_tfim_epstein"
    if _skip(out_dir, name, force):
        return
    t0 = time.perf_counter()
    arrays: dict[str, np.ndarray] = {"g": G_GRID}
    summary: dict = {"Ls": [], "per_L": {}, "autonomous": {}}
    for L in (6, 8, 10, 12, 14):
        ops, X, meta = _tfim_dataset(L, G_GRID)
        H_z, H_x, _ = ops
        # Train pathfinder AE strictly inside the deep paramagnetic phase (Zhou et al. Alg. 1)
        # so the latent centroid loss peaks cleanly at the finite-size critical point g_c(L).
        pm_mask = G_GRID < -1.55
        ae = MLPAutoencoderNP(X.shape[1], hidden=64, dz=10, seed=SEED)
        ae.train(X[pm_mask], loss_type="fidelity", epochs=250)
        Z_pm, _ = ae.encode(X[pm_mask])
        mu_pm = np.mean(Z_pm, axis=0)
        dLdg = np.zeros(len(G_GRID))
        bound = np.zeros(len(G_GRID))
        perp_norm = np.zeros(len(G_GRID))
        for i, gv in enumerate(G_GRID):
            psi = X[i]
            _, grad_psi = ae.centroid_loss_and_grad_x(psi, mu_pm)
            grad_psi = np.asarray(grad_psi, dtype=np.float64)
            H = (H_z + float(gv) * H_x).tocsr().astype(np.float64)
            E0_i = float(meta["E0"][i])
            dLdg[i] = tfim_epstein_adjoint(H, E0_i, psi, grad_psi, H_x=H_x)
            perp = grad_psi - psi * float(psi @ grad_psi)
            pn = float(np.linalg.norm(perp))
            perp_norm[i] = pn
            bound[i] = float(pn * np.sqrt(meta["g_gg"][i]))
        norm_dLdg = np.where(perp_norm > 1e-12, np.abs(dLdg) / np.where(perp_norm > 1e-12, perp_norm, 1.0), 0.0)
        required = [meta[k] for k in ("E0", "gap_odd", "gap_even", "parity_me", "g_gg")]
        nan_count = int(sum(int(np.isnan(a).sum()) for a in required))
        nan_count += int(np.isnan(dLdg).sum() + np.isnan(bound).sum())
        idx_gg = int(np.argmax(meta["g_gg"]))
        idx_dl = int(np.argmax(np.abs(dLdg)))
        pfx = f"L{L}_"
        arrays[pfx + "E0"] = meta["E0"]
        arrays[pfx + "gap_odd"] = meta["gap_odd"]
        arrays[pfx + "gap_even"] = meta["gap_even"]
        arrays[pfx + "parity_me"] = meta["parity_me"]
        arrays[pfx + "g_gg"] = meta["g_gg"]
        arrays[pfx + "abs_dLdg"] = np.abs(dLdg)
        arrays[pfx + "bound"] = bound
        arrays[pfx + "perp_norm"] = perp_norm
        arrays[pfx + "norm_dLdg"] = norm_dLdg
        summary["Ls"].append(int(L))
        summary["per_L"][str(L)] = {
            "peak_g_gg": float(meta["g_gg"][idx_gg]),
            "g_at_peak_g_gg": float(G_GRID[idx_gg]),
            "peak_abs_dLdg": float(abs(dLdg[idx_dl])),
            "peak_norm_dLdg": float(np.max(norm_dLdg)),
            "g_at_peak_abs_dLdg": float(G_GRID[idx_dl]),
            "peak_bound": float(np.max(bound)),
            "max_bound_violation": float(np.max(np.abs(dLdg) - bound)),
            "max_parity_me": float(np.max(meta["parity_me"])),
            "nan_count": nan_count,
        }
        print(
            f"[1a] L={L} peak g_gg={meta['g_gg'][idx_gg]:.4g} at g={G_GRID[idx_gg]:.3f} "
            f"peak |dL/dg|={abs(dLdg[idx_dl]):.4g} nan={nan_count}",
            flush=True,
        )
    for i, g0 in enumerate((-0.3, -0.5, -1.5)):
        res = run_autonomous_tfim(L=10, g0=g0, seed=i)
        arrays[f"auto{i}_g_traj"] = res["g_traj"]
        arrays[f"auto{i}_loss_traj"] = res["loss_traj"]
        arrays[f"auto{i}_grad_traj"] = res["grad_traj"]
        arrays[f"auto{i}_boot_steps"] = res["boot_steps"]
        summary["autonomous"][f"g0={g0}"] = {
            "g_final": float(res["g_final"]),
            "g_min": float(np.min(res["g_traj"])) if len(res["g_traj"]) else None,
            "g_max": float(np.max(res["g_traj"])) if len(res["g_traj"]) else None,
            "boot_steps": [int(s) for s in res["boot_steps"]],
        }
        print(f"[1a] autonomous g0={g0} -> g_final={res['g_final']:.4f}", flush=True)
    summary["wall_sec"] = float(time.perf_counter() - t0)
    _save(out_dir, name, arrays, summary)


# ---------------------------------------------------------------------------
# exp1b — 4-generation review benchmark (TFIM 1D + QWZ 2D)
# ---------------------------------------------------------------------------

def exp1b_review_benchmark(out_dir: Path, force: bool) -> None:
    name = "exp1b_review_benchmark"
    if _skip(out_dir, name, force):
        return
    t0 = time.perf_counter()
    wall: dict[str, float] = {}

    def timed(key, fn):
        s = time.perf_counter()
        out = fn()
        wall[key] = float(time.perf_counter() - s)
        return out

    # --- datasets -------------------------------------------------------
    _, X_tfim, _ = _tfim_dataset(10, G_GRID)
    phase_tfim = (G_GRID > -1.0).astype(int)       # 1 = PM (label arbitrary for ARI)
    nontrivial_tfim = G_GRID > -1.0                # SSB = ordered/nontrivial
    trivial_tfim = G_GRID < -1.6                   # deep PM train corner

    m_vals = np.linspace(-2.8, 2.8, 35)
    a_vals = np.linspace(0.0, 1.4, 21)
    M, A, X_qwz, C_flat = _qwz_dataset(m_vals, a_vals, N=16)
    nontrivial_qwz = C_flat != 0
    trivial_qwz = (C_flat == 0) & (np.abs(M.ravel()) > 2.2)

    # --- Gen 1 -----------------------------------------------------------
    sup_t = timed("supervised_tfim", lambda: run_supervised_tfim(G_GRID, X_tfim, seed=SEED))
    sup_q = timed(
        "supervised_qwz",
        lambda: run_supervised_qwz2d(X_qwz, C_flat, M.ravel(), A.ravel(), seed=SEED),
    )
    # --- Gen 2 -----------------------------------------------------------
    pca_t = timed("pca_tfim", lambda: run_pca(X_tfim, phase_tfim))
    pca_q = timed("pca_qwz", lambda: run_pca(X_qwz, C_flat))
    dmap_t = timed("dmap_tfim", lambda: run_diffusion_maps(X_tfim, phase_tfim))
    dmap_q = timed("dmap_qwz", lambda: run_diffusion_maps(X_qwz, C_flat))
    ae_t = timed(
        "ae_tfim",
        lambda: run_ae_anomaly(X_tfim[trivial_tfim], X_tfim, nontrivial_tfim, seed=SEED),
    )
    ae_q = timed(
        "ae_qwz",
        lambda: run_ae_anomaly(X_qwz[trivial_qwz], X_qwz, nontrivial_qwz, seed=SEED),
    )
    # --- Gen 3 -----------------------------------------------------------
    lbc = timed(
        "lbc_tfim",
        lambda: run_learning_by_confusion(
            G_GRID, X_tfim, np.linspace(-1.9, -0.1, 37), seed=SEED
        ),
    )
    pred_t = timed("prediction_tfim", lambda: run_prediction_based(G_GRID, X_tfim, seed=SEED))
    pts = np.stack([M.ravel(), A.ravel()], axis=1)
    # Label-free physics scalar for GP active learning: BZ-averaged <sigma_z> = mean(dhat_z).
    gp_scalar = X_qwz.reshape(len(C_flat), 16, 16, 3)[:, :, :, 2].mean(axis=(1, 2))
    gp = timed(
        "gp_qwz",
        lambda: run_gp_active_qwz2d(pts, gp_scalar, C_flat, seed=SEED),
    )
    # --- Gen 4 -----------------------------------------------------------
    auto_t = timed("autonomous_tfim", lambda: run_autonomous_tfim(L=10, g0=-0.3, seed=SEED))
    auto_q = timed("autonomous_qwz", lambda: run_autonomous_qwz2d(N=16, seed=SEED))

    arrays = {
        "g_tfim": G_GRID,
        "p_pm": sup_t["p_pm"],
        "tfim_phase_labels": phase_tfim,
        "pca_scores_tfim": pca_t["scores"],
        "dmap_coords_tfim": dmap_t["coords"],
        "ae_err_tfim": ae_t["err"],
        "lbc_cuts": lbc["cut_grid"],
        "lbc_acc": lbc["acc"],
        "pred_params_sorted": pred_t["params_sorted"],
        "pred_p_hat_sorted": pred_t["p_hat_sorted"],
        "pred_susceptibility": pred_t["susceptibility"],
        "auto_tfim_g_traj": auto_t["g_traj"],
        "auto_tfim_loss_traj": auto_t["loss_traj"],
        "auto_tfim_grad_traj": auto_t["grad_traj"],
        "m_grid": M,
        "alpha_grid": A,
        "chern_grid": C_flat.reshape(M.shape),
        "chern_flat": C_flat,
        "qwz_pred": sup_q["pred"],
        "pca_scores_qwz": pca_q["scores"],
        "dmap_coords_qwz": dmap_q["coords"],
        "ae_err_qwz": ae_q["err"],
        "gp_queried_coords": gp["queried_coords"],
        "gp_queried_idx": gp["queried_idx"],
        "gp_posterior_mean": gp["posterior_mean"].reshape(M.shape),
        "gp_posterior_std": gp["posterior_std"].reshape(M.shape),
        "auto_qwz_coords_traj": auto_q["coords_traj"],
        "auto_qwz_chern_traj": auto_q["chern_traj"],
        "auto_qwz_loss_traj": auto_q["loss_traj"],
    }
    summary = {
        "g_c_est": float(sup_t["g_c_est"]),
        "g_c_err": float(abs(sup_t["g_c_est"] - (-1.0))),
        "tfim_g_c_err": float(abs(sup_t["g_c_est"] - (-1.0))),
        "qwz_accuracy": float(sup_q["accuracy"]),
        "unseen_recall": float(sup_q["unseen_recall"]),
        "qwz_unseen_recall": float(sup_q["unseen_recall"]),
        "qwz_unseen_accuracy": float(sup_q["unseen_accuracy"]),
        "pca_ari": float(pca_q["ari"]),
        "qwz_pca_ari": float(pca_q["ari"]),
        "tfim_pca_ari": float(pca_t["ari"]),
        "dmap_ari": float(dmap_q["ari"]),
        "qwz_dmap_ari": float(dmap_q["ari"]),
        "tfim_dmap_ari": float(dmap_t["ari"]),
        "ae_auroc": float(ae_q["auroc"]),
        "qwz_ae_auroc": float(ae_q["auroc"]),
        "tfim_ae_auroc": float(ae_t["auroc"]),
        "tfim_lbc_peak_cut": float(lbc["peak_cut"]),
        "tfim_prediction_peak_param": float(pred_t["peak_param"]),
        "gp_sectors": int(gp["n_sectors_found"]),
        "qwz_gp_sectors": int(gp["n_sectors_found"]),
        "gp_uniform_sectors": int(gp["uniform_sectors_count"]),
        "gp_sectors_found": [int(s) for s in gp["sectors_found"]],
        "auto_sectors": int(auto_q["n_sectors_found"]),
        "qwz_auto_sectors": int(auto_q["n_sectors_found"]),
        "qwz_auto_sectors_found": [int(s) for s in auto_q["sectors_found"]],
        "tfim_auto_g_final": float(auto_t["g_final"]),
        "wall_sec": wall,
    }
    summary["total_wall_sec"] = float(time.perf_counter() - t0)
    _save(out_dir, name, arrays, summary)
    print(f"[1b] done in {summary['total_wall_sec']:.1f}s g_c_err={summary['g_c_err']:.3f}", flush=True)


# ---------------------------------------------------------------------------
# exp1c — (a) Rz(pi) symmetry latent shift, (b) TRIM vs off-TRIM singularity
# ---------------------------------------------------------------------------

def _exp1c_symmetry() -> dict:
    rng = np.random.default_rng(SEED)
    H, N = 16, 33
    thetas = []
    while len(thetas) < 50:
        th = rng.standard_normal(3 * H + 2)
        th /= np.linalg.norm(th)
        thetas.append(th)
    tables = make_qwz_tables(N, H)
    X_dhat, X_qgt, X_dhat_r, X_qgt_r = [], [], [], []
    for th in thetas:
        th_r = th.copy()
        th_r[:2 * H] = -th_r[:2 * H]  # (a, b) -> (-a, -b); c, e, m unchanged
        dh, _ = qwz_dhat_forward(th, tables)
        dh_r, _ = qwz_dhat_forward(th_r, tables)
        X_dhat.append(dh.ravel())
        X_dhat_r.append(dh_r.ravel())
        X_qgt.append(qgt_from_dhat(dh).ravel())
        X_qgt_r.append(qgt_from_dhat(dh_r).ravel())
    X_dhat, X_qgt = np.stack(X_dhat), np.stack(X_qgt)
    X_dhat_r, X_qgt_r = np.stack(X_dhat_r), np.stack(X_qgt_r)

    def latent_shift(X, Xr):
        ae = MLPAutoencoderNP(X.shape[1], hidden=32, dz=8, seed=SEED)
        ae.train(X, loss_type="mse", epochs=300)
        Z, _ = ae.encode(X)
        Zr, _ = ae.encode(Xr)
        return np.linalg.norm(Zr - Z, axis=1)

    shift_dhat = latent_shift(X_dhat, X_dhat_r)
    shift_qgt = latent_shift(X_qgt, X_qgt_r)
    return {
        "thetas": np.stack(thetas),
        "shift_dhat": shift_dhat,
        "shift_qgt": shift_qgt,
        "qgt_input_max_diff": float(np.max(np.abs(X_qgt - X_qgt_r))),
        "dhat_input_mean_diff": float(np.mean(np.linalg.norm(X_dhat - X_dhat_r, axis=1))),
    }


def _exp1c_singularity() -> dict:
    """Dirac-crossing gradient scaling: TRIM (pi, pi) vs irrational off-TRIM.

    Evaluates |dL / d h_x| at h_x = 0 for a uniform transverse perturbation
    H(k) -> (d_x + h_x) sigma_x + d_y sigma_y + d_z sigma_z with a fixed unit
    probe L = u . dhat (u_x = 1/N on every k-point). At (pi, pi) (alpha=0,
    m_c=+2), even N=32 lands directly on the Dirac node so |dL/dh_x| ~ 1/|m-m_c|
    (exact slope -1), while odd N=33 misses (pi, pi) by pi/33 and saturates at
    O(N/pi). At the irrational off-TRIM crossing (alpha=0.8, m_c=-0.375), both
    N=32 and N=33 miss the Dirac node and saturate at O(N).
    """
    deltas = np.logspace(-6, 0, 25)
    configs = {
        "trim": (0.0, 2.0),       # TRIM Dirac at (pi, pi): on N=32, missed by N=33
        "offtrim": (0.8, -0.375),  # Irrational off-TRIM Dirac (0, +/-arccos(-0.625))
    }
    out: dict[str, np.ndarray] = {"deltas": deltas}
    summary: dict = {}
    for tag, (alpha, mc) in configs.items():
        for N in (32, 33):
            tables = make_qwz_tables(N, H=2)
            vals = []
            for dlt in deltas:
                th = qwz_slice_theta(mc + float(dlt), alpha, H=2)
                dhat, cache = qwz_dhat_forward(th, tables, eps=1e-15)
                inv_norm = cache["inv_norm"]
                # d(dhat_x)/d(h_x) = (1 - dhat_x^2) / |d|; unit probe averages over BZ.
                ddhatx_dhx = (1.0 - dhat[:, :, 0] ** 2) * inv_norm
                vals.append(float(np.mean(ddhatx_dhx)))
            vals = np.asarray(vals, dtype=np.float64)
            key = f"{tag}{N}"
            out[f"{key}_abs_dLdm"] = vals
            small = deltas <= 1e-3
            slope = float(np.polyfit(np.log(deltas[small]), np.log(vals[small]), 1)[0]) if small.sum() > 2 else float("nan")
            summary[key] = {
                "alpha": float(alpha),
                "m_c": float(mc),
                "N": int(N),
                "probe": "transverse_hx_mean_d_dhatx_dhx",
                "abs_dLdm_at_1e-6": float(vals[0]),
                "abs_dLdm_at_1e-3": float(vals[int(np.argmin(np.abs(deltas - 1e-3)))]),
                "loglog_slope_small_delta": slope,
            }
    return {"arrays": out, "summary": summary}


def exp1c_sym_singularity(out_dir: Path, force: bool) -> None:
    name = "exp1c_sym_singularity"
    if _skip(out_dir, name, force):
        return
    t0 = time.perf_counter()
    sym = _exp1c_symmetry()
    sing = _exp1c_singularity()
    arrays = {
        "thetas": sym["thetas"],
        "shift_dhat": sym["shift_dhat"],
        "shift_qgt": sym["shift_qgt"],
        **sing["arrays"],
    }
    summary = {
        "symmetry": {
            "mean_shift_dhat": float(np.mean(sym["shift_dhat"])),
            "max_shift_dhat": float(np.max(sym["shift_dhat"])),
            "mean_shift_qgt": float(np.mean(sym["shift_qgt"])),
            "max_shift_qgt": float(np.max(sym["shift_qgt"])),
            "qgt_input_max_diff": float(sym["qgt_input_max_diff"]),
            "dhat_input_mean_diff": float(sym["dhat_input_mean_diff"]),
        },
        "singularity": sing["summary"],
        "wall_sec": float(time.perf_counter() - t0),
    }
    _save(out_dir, name, arrays, summary)
    print(f"[1c] done mean shift dhat={summary['symmetry']['mean_shift_dhat']:.4g} "
          f"qgt={summary['symmetry']['mean_shift_qgt']:.4g}", flush=True)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Suite 1 local experiments")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
    )
    ap.add_argument("--force", action="store_true", help="rerun even if outputs exist")
    ap.add_argument("--only", choices=("all", "1a", "1b", "1c"), default="all")
    args = ap.parse_args()
    if args.only in ("all", "1a"):
        exp1a_tfim_epstein(args.out_dir, args.force)
    if args.only in ("all", "1b"):
        exp1b_review_benchmark(args.out_dir, args.force)
    if args.only in ("all", "1c"):
        exp1c_sym_singularity(args.out_dir, args.force)


if __name__ == "__main__":
    main()

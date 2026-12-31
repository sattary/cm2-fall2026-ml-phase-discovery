"""Seminar slide figures from existing data only (zero simulations re-run).

Loaders and palette are reused verbatim from ``mlpd.plotting``; this module
only adds larger seminar typography and the 10 dedicated slide panels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from mlpd.plotting import (
    ARM_STYLE,
    BLUE,
    CHARCOAL,
    CHERN_COLORS,
    CHERN_BOUNDS,
    CHERN_VALUES,
    FIG4_ARMS,
    GC_TFIM,
    GOLD,
    GREY,
    INK,
    PINK,
    TEAL,
    VERMILLION,
    NATURE_RC,
    _arr,
    _chern_boundaries,
    _collect_arm,
    _edges,
    _finite_xy,
    _grid_axes,
    _json,
    _norm_dldg,
    _npz,
    _num,
    _show_chern,
    rare_sector_table,
)

SLIDE_RC: dict[str, object] = {
    **NATURE_RC,
    "font.size": 9.5,
    "axes.labelsize": 10.2,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.minor.size": 2.2,
    "ytick.minor.size": 2.2,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": 8.5,
}

LW = 1.8
MS = 5.5


def _clean(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(which="both", direction="in")


def _title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10.5, fontweight="bold", pad=6)


def _pill(ax, x, y, text, ha="left", va="top", fontsize=8.8):
    return ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
        color=INK, zorder=8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#AAAAAA",
                  lw=0.7, alpha=0.95),
    )


def _chern_colorbar(fig, im, ax) -> None:
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, aspect=16)
    cbar.set_ticks(CHERN_VALUES)
    cbar.set_ticklabels([r"$-3$", r"$-1$", "$0$", r"$+1$", r"$+3$"])
    cbar.ax.tick_params(labelsize=8.5, length=2.5, width=0.6, pad=2)
    cbar.set_label(r"Chern number $C$", fontsize=9.5, labelpad=4)
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor("#444444")


def _legend(ax, loc="best", **kw):
    kw.setdefault("handlelength", 1.7)
    kw.setdefault("labelspacing", 0.3)
    leg = ax.legend(loc=loc, fontsize=8.5,
                    frameon=True, framealpha=0.92, edgecolor="none", **kw)
    leg.set_zorder(9)
    return leg


DPI_META = {"Creator": "", "Producer": ""}


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, metadata=DPI_META)
    plt.close(fig)
    return path


def fig_s04(data_dir: Path, out_dir: Path) -> Path:
    exp1b = _npz(data_dir, "exp1b_review_benchmark.npz")
    j1b = _json(data_dir, "exp1b_review_benchmark.json")
    g_c_est = _num(j1b.get("g_c_est"))
    unseen = _num(j1b.get("qwz_unseen_accuracy"))

    with mpl.rc_context(SLIDE_RC):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.4, 3.0),
                                         layout="constrained")
        g, p_pm = _arr(exp1b, "g_tfim"), _arr(exp1b, "p_pm")
        x, y = _finite_xy(g, p_pm)
        ax_l.plot(x, y, color=TEAL, marker="o", ms=MS, lw=LW,
                  label=r"supervised MLP $p_{\mathrm{PM}}$", zorder=3)
        ax_l.axvline(GC_TFIM, color=INK, ls="--", lw=1.3,
                     label=r"$g_c=-1$ (exact)", zorder=1)
        if g_c_est is not None:
            ax_l.axvline(g_c_est, color=VERMILLION, lw=1.6,
                         label=fr"$g_c^{{\mathrm{{est}}}}={g_c_est:.2f}$", zorder=2)
        ax_l.set_xlim(float(np.min(g)), float(np.max(g)))
        ax_l.set_ylim(-0.05, 1.08)
        ax_l.set_xlabel(r"Transverse field $g$")
        ax_l.set_ylabel(r"MLP probability $p_{\mathrm{PM}}$")
        _legend(ax_l, "lower left", handlelength=1.6)
        _title(ax_l, "1D TFIM: supervised MLP")
        _clean(ax_l)

        im = _show_chern(ax_r, exp1b)
        _chern_boundaries(ax_r, exp1b, lw=1.0)
        _chern_colorbar(fig, im, ax_r)
        grids = _grid_axes(exp1b)
        if grids is not None:
            m_vals, a_vals, C = grids
            mask = np.abs(C) == 3
            if mask.any():
                ii, jj = np.where(mask)
                k = ii[np.argmax(a_vals[jj])]
                tx, ty = float(m_vals[k]), float(a_vals[jj][np.argmax(a_vals[jj])])
                acc_txt = f"{unseen * 100:.0f}%" if unseen is not None else "0%"
                ax_r.annotate(
                    "Trained on $\\alpha=0$ only\n"
                    f"Unseen $|C|=3$ accuracy: {acc_txt}",
                    xy=(tx, ty), xycoords="data",
                    xytext=(0.04, 0.97), textcoords="axes fraction",
                    ha="left", va="top", fontsize=8.8, color=INK, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white",
                              ec="#AAAAAA", lw=0.7, alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color=VERMILLION, lw=1.6),
                )
        ax_r.set_xlabel(r"Mass $m$")
        ax_r.set_ylabel(r"Second harmonic $\alpha$")
        _title(ax_r, r"2D QWZ: exact Chern number")
        _clean(ax_r)
        return _save(fig, out_dir, "s04_gen1_unseen.pdf")


def fig_s05(data_dir: Path, out_dir: Path) -> Path:
    exp1b = _npz(data_dir, "exp1b_review_benchmark.npz")
    j1b = _json(data_dir, "exp1b_review_benchmark.json")

    with mpl.rc_context(SLIDE_RC):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.4, 3.0),
                                         layout="constrained")
        err = _arr(exp1b, "ae_err_qwz")
        grids = _grid_axes(exp1b)
        m_vals, a_vals, C = grids
        logerr = np.log10(np.maximum(err.reshape(C.shape), 1e-16)).T
        im = ax_l.imshow(logerr, extent=(_edges(m_vals)[0], _edges(m_vals)[-1],
                                         _edges(a_vals)[0], _edges(a_vals)[-1]),
                         origin="lower", cmap=mpl.colormaps["GnBu"],
                         interpolation="nearest", aspect="auto")
        _chern_boundaries(ax_l, exp1b, lw=1.0)
        auroc = _num(j1b.get("qwz_ae_auroc"))
        if auroc is not None:
            _pill(ax_l, 0.04, 0.97, f"AE anomaly AUROC = {auroc:.2f}")
        ax_l.set_xlabel(r"Mass $m$")
        ax_l.set_ylabel(r"Second harmonic $\alpha$")
        _title(ax_l, "2D QWZ: trivial-trained autoencoder")
        cbar = fig.colorbar(im, ax=ax_l, fraction=0.045, pad=0.03, aspect=16)
        cbar.ax.tick_params(labelsize=8.5, length=2.5, width=0.6, pad=2)
        cbar.set_label(r"$\log_{10}$ recon. error", fontsize=9.5, labelpad=4)
        cbar.outline.set_linewidth(0.6)
        cbar.outline.set_edgecolor("#444444")
        _clean(ax_l)

        groups = ["1D TFIM", "2D QWZ"]
        pca = [_num(j1b.get("tfim_pca_ari")), _num(j1b.get("qwz_pca_ari"))]
        dmap = [_num(j1b.get("tfim_dmap_ari")), _num(j1b.get("qwz_dmap_ari"))]
        xg = np.arange(2, dtype=float)
        w = 0.32
        b1 = ax_r.bar(xg - w / 2 - 0.02, pca, width=w, color=TEAL,
                      label="PCA", zorder=3)
        b2 = ax_r.bar(xg + w / 2 + 0.02, dmap, width=w, color=VERMILLION,
                      label="Diffusion Maps", zorder=3)
        for bars in (b1, b2):
            for rect in bars:
                ax_r.text(rect.get_x() + rect.get_width() / 2,
                          rect.get_height() + 0.025, f"{rect.get_height():.2f}",
                          ha="center", va="bottom", fontsize=9.5,
                          fontweight="bold", color=INK)
        ax_r.set_xticks(xg)
        ax_r.set_xticklabels(groups)
        ax_r.set_ylim(0, 0.85)
        ax_r.set_ylabel("Adjusted Rand index (ARI)")
        _legend(ax_r, "upper right")
        _title(ax_r, "Unsupervised embeddings")
        _clean(ax_r)
        return _save(fig, out_dir, "s05_gen2_embeddings.pdf")


def fig_s06(data_dir: Path, out_dir: Path) -> Path:
    exp1b = _npz(data_dir, "exp1b_review_benchmark.npz")
    j1b = _json(data_dir, "exp1b_review_benchmark.json")

    with mpl.rc_context(SLIDE_RC):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.4, 3.0),
                                         layout="constrained")
        cuts, acc = _arr(exp1b, "lbc_cuts"), _arr(exp1b, "lbc_acc")
        ps, susc = _arr(exp1b, "pred_params_sorted"), _arr(exp1b, "pred_susceptibility")
        x, y = _finite_xy(cuts, acc)
        ax_l.plot(x, y, color=TEAL, marker="o", ms=MS, lw=LW,
                  label="Learning by Confusion accuracy", zorder=3)
        k = int(np.argmax(y))
        ax_l.scatter([x[k]], [y[k]], s=190, marker="*", color=TEAL,
                     edgecolors="white", linewidths=0.8, zorder=5)
        xs, ys = _finite_xy(ps, susc)
        yn = ys / float(np.max(ys))
        ax_l.plot(xs, yn, color=VERMILLION, lw=LW,
                  label=r"Normalized $|\,d\hat{g}/dg\,|$", zorder=3)
        k2 = int(np.argmax(yn))
        ax_l.scatter([xs[k2]], [yn[k2]], s=190, marker="*", color=VERMILLION,
                     edgecolors="white", linewidths=0.8, zorder=5)
        ax_l.axvline(GC_TFIM, color=INK, ls="--", lw=1.3,
                     label=r"$g_c=-1$ (exact)", zorder=1)
        lo = 0.0 if float(np.min(y)) < 0.45 else 0.45
        ax_l.set_ylim(lo, 1.08)
        ax_l.set_xlabel(r"Trial cut $g'$ (field $g$)")
        ax_l.set_ylabel("Accuracy / normalized response")
        _legend(ax_l, "lower left", handlelength=1.6)
        _title(ax_l, "TFIM: label-free (stars = peaks)")
        _clean(ax_l)

        im = _show_chern(ax_r, exp1b, alpha=0.35)
        _chern_boundaries(ax_r, exp1b, lw=1.0)
        q = np.asarray(exp1b.get("gp_queried_coords"), dtype=np.float64)
        ax_r.scatter(q[:, 0], q[:, 1], s=30, color=TEAL, alpha=0.95,
                     edgecolors="white", linewidths=0.5, zorder=5)
        nq = int(q.shape[0])
        n_sec = _num(j1b.get("qwz_gp_sectors"))
        n_tot = len(np.unique(np.asarray(exp1b.get("chern_grid"))))
        _pill(ax_r, 0.04, 0.97,
              f"{nq} label-free queries\n"
              f"{int(n_sec)}/{n_tot} Chern sectors" if n_sec else f"{nq} label-free queries")
        ax_r.set_xlabel(r"Mass $m$")
        ax_r.set_ylabel(r"Second harmonic $\alpha$")
        _title(ax_r, "2D QWZ: GP active learning")
        _clean(ax_r)
        return _save(fig, out_dir, "s06_gen3_labelfree.pdf")


def fig_s07(data_dir: Path, out_dir: Path) -> Path:
    exp1b = _npz(data_dir, "exp1b_review_benchmark.npz")
    j1b = _json(data_dir, "exp1b_review_benchmark.json")

    with mpl.rc_context(SLIDE_RC):
        fig, ax = plt.subplots(1, 1, figsize=(3.7, 3.0), layout="constrained")
        im = _show_chern(ax, exp1b)
        _chern_boundaries(ax, exp1b, lw=1.1)
        traj = np.asarray(exp1b.get("auto_qwz_coords_traj"), dtype=np.float64)
        ax.plot(traj[:, 0], traj[:, 1], color=INK, lw=LW, zorder=4)
        ax.scatter([traj[0, 0]], [traj[0, 1]], s=110, marker="s",
                   facecolors="none", edgecolors=INK, linewidths=1.8, zorder=5,
                   label="start ($C=0$)")
        ax.scatter([traj[-1, 0]], [traj[-1, 1]], s=130, marker="^",
                   color=VERMILLION, edgecolors=INK, linewidths=0.6, zorder=5,
                   label="end")
        found = j1b.get("qwz_auto_sectors_found")
        n_found = len(found) if isinstance(found, list) else int(j1b.get("qwz_auto_sectors"))
        n_tot = len(np.unique(np.asarray(exp1b.get("chern_grid"))))
        _pill(ax, 0.04, 0.04, f"{n_found}/{n_tot} sectors", va="bottom")
        ax.set_xlabel(r"Mass $m$")
        ax.set_ylabel(r"Second harmonic $\alpha$")
        _title(ax, "Autonomous walk: single $C=0$ start")
        _legend(ax, "upper right")
        _chern_colorbar(fig, im, ax)
        _clean(ax)
        return _save(fig, out_dir, "s07_gen4_qwz_walk.pdf")


def fig_s09(data_dir: Path, out_dir: Path) -> Path:
    exp1a = _npz(data_dir, "exp1a_tfim_epstein.npz")

    with mpl.rc_context(SLIDE_RC):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.5, 2.85),
                                         layout="constrained")
        g = _arr(exp1a, "g")
        dl = _norm_dldg(exp1a, 12)
        gg12 = _arr(exp1a, "L12_g_gg")
        bound = np.sqrt(gg12)
        x, y = _finite_xy(g, dl)
        _, yb = _finite_xy(g, bound)
        ax_l.fill_between(x, y, np.maximum(yb, y), color=TEAL, alpha=0.16,
                          lw=0, zorder=1, label="Cauchy-Schwarz gap")
        ax_l.plot(x, yb, color=CHARCOAL, ls="--", lw=1.5,
                  label=r"$\sqrt{g_{gg}(g)}=\sqrt{\chi_F(g)}$", zorder=3)
        ax_l.plot(x, y, color=TEAL, lw=LW,
                  label=r"$|\partial_g\mathcal{L}|/\|(I-P_0)\nabla_\psi\mathcal{L}\|_2$",
                  zorder=4)
        ax_l.axvline(GC_TFIM, color=INK, ls=":", lw=1.3, zorder=1)
        ax_l.set_xlim(float(np.min(g)), float(np.max(g)))
        ax_l.set_ylim(0.0, float(np.nanmax(yb)) * 1.18 + 1e-12)
        ax_l.set_xlabel(r"Transverse field $g$")
        ax_l.set_ylabel(r"$|\partial_g\mathcal{L}|/\|(I-P_0)\nabla_\psi\mathcal{L}\|_2$")
        gap = _arr(exp1a, "L12_gap_even")
        ax2 = ax_l.twinx()
        xg, yg = _finite_xy(g, gap)
        mg = xg <= -0.07
        ax2.plot(xg[mg], yg[mg], color=GOLD, ls="-.", lw=1.6,
                 label=r"$\Delta E_{\mathrm{even}}$", zorder=3)
        ax2.set_ylabel(r"$\Delta E_{\mathrm{even}}$", color=GOLD)
        ax2.tick_params(axis="y", colors=GOLD, labelsize=9.0)
        ax2.spines["top"].set_visible(False)
        ax2.set_ylim(0.0, float(np.nanmax(yg[mg])) * 1.25 + 1e-12)
        par = _arr(exp1a, "L12_parity_me")
        pmax = float(np.nanmax(np.abs(par)))
        e10 = int(np.floor(np.log10(max(pmax, 1e-30))))
        mant = pmax / (10.0 ** e10)
        _pill(ax_l, 0.04, 0.97,
              r"$|\langle\psi_1^{\mathrm{odd}}|\partial_g H|\psi_0\rangle|_{\max} = "
              f"{mant:.1f}\\times 10^{{{e10}}}$")
        h1, l1 = ax_l.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax_l.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.5,
                    handlelength=1.6, labelspacing=0.3, frameon=True,
                    framealpha=0.92, edgecolor="none")
        _title(ax_l, r"TFIM $L=12$: Epstein gradient audit")
        _clean(ax_l)

        Ls, peaks_d, peaks_s = [], [], []
        for L in (6, 8, 10, 12, 14):
            nrm_L, gg_L = _norm_dldg(exp1a, L), _arr(exp1a, f"L{L}_g_gg")
            Ls.append(float(L))
            peaks_d.append(float(np.nanmax(nrm_L)))
            peaks_s.append(float(np.sqrt(np.nanmax(gg_L))))
        Ls_a = np.asarray(Ls, dtype=float)
        pd_a, ps_a = np.asarray(peaks_d), np.asarray(peaks_s)
        ax_r.plot(Ls_a, pd_a, color=TEAL, marker="o", ms=6, lw=LW,
                  label=r"$\max$ norm. $|\partial_g\mathcal{L}|$", zorder=3)
        ax_r.plot(Ls_a, ps_a, color=VERMILLION, marker="s", ms=6, lw=LW,
                  ls="--", label=r"$\sqrt{\max\,\chi_F}$", zorder=3)
        ref = pd_a[0] * 0.72 * Ls_a / Ls_a[0]
        ax_r.plot(Ls_a, ref, color="#777777", ls=":", lw=1.5,
                  label=r"$\propto L$ guide", zorder=2)
        ax_r.set_xscale("log")
        ax_r.set_yscale("log")
        lo_l, hi_l = ax_r.get_ylim()
        ax_r.set_ylim(lo_l * 0.85, hi_l * 1.9)
        ax_r.set_xticks(Ls_a)
        ax_r.set_xticklabels([str(int(v)) for v in Ls_a])
        ax_r.set_xlabel(r"Chain length $L$")
        ax_r.set_ylabel("Peak magnitude")
        slope = float(np.polyfit(np.log(Ls_a), np.log(ps_a), 1)[0])
        _pill(ax_r, 0.04, 0.97, rf"$\sqrt{{\chi_F^{{\max}}}} \propto L^{{{slope:.2f}}}$")
        _legend(ax_r, "center right")
        _title(ax_r, "Finite-size scaling")
        _clean(ax_r)
        return _save(fig, out_dir, "s09_tfim_parity.pdf")


def fig_s10(data_dir: Path, out_dir: Path) -> Path:
    exp1c = _npz(data_dir, "exp1c_sym_singularity.npz")
    j1c = _json(data_dir, "exp1c_sym_singularity.json")
    sing = j1c.get("singularity") or {}
    slope = _num((sing.get("trim32") or {}).get("loglog_slope_small_delta"))

    with mpl.rc_context(SLIDE_RC):
        fig, ax = plt.subplots(1, 1, figsize=(3.9, 3.0), layout="constrained")
        deltas = _arr(exp1c, "deltas")
        series = [
            ("trim32", TEAL, "-", "o", rf"TRIM $32^2$ (slope ${slope:.3f}$)" if slope is not None else r"TRIM $32^2$"),
            ("trim33", TEAL, "--", "s", r"TRIM $33^2$"),
            ("offtrim32", VERMILLION, "-", "o", r"off-TRIM $32^2$"),
            ("offtrim33", VERMILLION, "--", "s", r"off-TRIM $33^2$"),
        ]
        for key, col, ls, mk, lab in series:
            v = _arr(exp1c, f"{key}_abs_dLdm")
            xx, yy = _finite_xy(deltas, v)
            m = yy > 0
            ax.loglog(xx[m], yy[m], color=col, ls=ls, marker=mk, ms=MS,
                      lw=LW, mfc="white" if ls == "--" else col,
                      label=lab, zorder=3)
        trim = _arr(exp1c, "trim32_abs_dLdm")
        k = int(np.argmin(np.abs(deltas - 1e-2)))
        grid = np.logspace(np.log10(deltas.min()), np.log10(deltas.max()), 40)
        ax.loglog(grid, trim[k] * deltas[k] / grid, color="#777777", ls=":",
                  lw=1.5, label=r"$|\Delta m|^{-1}$ guide", zorder=2)
        off = _arr(exp1c, "offtrim32_abs_dLdm")
        pv = float(off[int(np.nanargmin(deltas))])
        ax.annotate(f"plateau $\\approx {pv:.2f}$", xy=(1e-3, pv),
                    xytext=(3e-3, pv * 4.0), fontsize=9.5, color=VERMILLION,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=VERMILLION, lw=1.0))
        ax.set_xlabel(r"$|m-m_c|$")
        ax.set_ylabel(r"$|\partial_{h_x}\mathcal{L}|$")
        _legend(ax, "upper right")
        _title(ax, "QWZ transverse response")
        _clean(ax)
        return _save(fig, out_dir, "s10_qwz_dirac.pdf")


def fig_s11(data_dir: Path, out_dir: Path) -> Path:
    fhs = _json(data_dir, "fhs_conv_seed0.json")
    per_N = fhs["per_N"]
    Ns = np.array(sorted(int(k) for k in per_N), dtype=float)
    agree = np.array([per_N[str(int(n))]["agreement_rate"] for n in Ns])
    err = np.array([per_N[str(int(n))]["mean_abs_err"] for n in Ns], dtype=float)

    with mpl.rc_context(SLIDE_RC):
        fig, ax = plt.subplots(1, 1, figsize=(5.8, 2.85), layout="constrained")
        ax.plot(Ns, agree, color=TEAL, marker="o", ms=6, lw=LW,
                label="Agreement with exact $C$", zorder=4)
        for n, a in zip(Ns, agree):
            ax.annotate(f"{a * 100:.1f}%", (n, a), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9.5,
                        fontweight="bold", color=TEAL)
        ax.set_ylim(0.0, 1.04)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(int(n)) for n in Ns])
        ax.set_xlabel(r"FHS lattice mesh $N$")
        ax.set_ylabel("Agreement with exact $C$", color=TEAL)
        ax.tick_params(axis="y", colors=TEAL)
        ax2 = ax.twinx()
        ax2.plot(Ns, err, color=GOLD, ls="--", marker="D", ms=6, lw=LW,
                 label=r"Mean $|\Delta C|$", zorder=3)
        for n, e in zip(Ns, err):
            yoff = 8 if n >= 384 else -16
            ax2.annotate(f"{e:.3f}", (n, e), textcoords="offset points",
                         xytext=(0, yoff), ha="center", fontsize=9.5,
                         fontweight="bold", color=GOLD)
        ax2.set_ylim(0.0, max(float(np.max(err)) * 1.35, 0.05))
        ax2.set_ylabel(r"Mean $|\Delta C|$", color=GOLD)
        ax2.tick_params(axis="y", colors=GOLD, labelsize=9.0)
        ax2.spines["top"].set_visible(False)
        _pill(ax, 0.03, 0.97,
              "Eq. (E1) exact: 0.27 ms/pt\n(~600x faster than $768^2$ FHS)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.5,
                  handlelength=1.7, frameon=True, framealpha=0.92,
                  edgecolor="none")
        _title(ax, "FHS vs exact Chern number")
        _clean(ax)
        return _save(fig, out_dir, "s11_fhs_vs_exact.pdf")


def fig_s12(data_dir: Path, out_dir: Path) -> Path:
    exp1c = _npz(data_dir, "exp1c_sym_singularity.npz")
    j1c = _json(data_dir, "exp1c_sym_singularity.json")

    with mpl.rc_context(SLIDE_RC):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.5, 2.85),
                                         layout="constrained",
                                         gridspec_kw={"width_ratios": [1.15, 1.0]})
        k_fine = np.linspace(0, np.pi / 2, 800)
        ax_l.plot(k_fine, np.sin(16 * k_fine), color=GREY, lw=1.4, alpha=0.75,
                  label=r"$\sin(16k)$", zorder=2)
        ax_l.axhline(0.0, color=INK, lw=1.0, zorder=1)
        j32 = np.arange(33)
        k32 = 2 * np.pi * j32 / 32
        k32 = k32[k32 <= np.pi / 2 + 1e-12]
        ax_l.scatter(k32, np.sin(16 * k32), s=85, color=BLUE, marker="o",
                     edgecolors="white", linewidths=0.7, zorder=4,
                     label=r"even $32^2$ (all zero)")
        j33 = np.arange(34)
        k33 = 2 * np.pi * j33 / 33
        k33 = k33[k33 <= np.pi / 2 + 1e-12]
        ax_l.scatter(k33, np.sin(16 * k33), s=95, color=GOLD, marker="^",
                     edgecolors=INK, linewidths=0.6, zorder=5,
                     label=r"odd $33^2$ (resolved)")
        ax_l.set_xlim(0, np.pi / 2)
        ax_l.set_ylim(-1.20, 1.62)
        ax_l.set_xlabel(r"$k$")
        ax_l.set_ylabel(r"$\sin(16k)$")
        _legend(ax_l, "upper right")
        _title(ax_l, r"Nyquist aliasing at $n=16$")
        _clean(ax_l)

        sd, sq = _arr(exp1c, "shift_dhat"), _arr(exp1c, "shift_qgt")
        n = min(sd.size, sq.size)
        xd = np.clip(sd[:n], 1e-16, None)
        xq = np.clip(sq[:n], 1e-16, None)
        ax_r.boxplot([xd, xq], positions=[0, 1], widths=0.4, patch_artist=True,
                     showfliers=False, zorder=2,
                     boxprops=dict(facecolor="white", edgecolor=INK, lw=1.1),
                     medianprops=dict(color=INK, lw=1.5),
                     whiskerprops=dict(color=INK, lw=1.0),
                     capprops=dict(color=INK, lw=1.0))
        for i in range(n):
            ax_r.plot([0, 1], [xd[i], xq[i]], color="#BBBBBB", lw=0.8,
                      alpha=0.55, zorder=1)
        rng = np.random.default_rng(0)
        for pos, vals, col in ((0, xd, VERMILLION), (1, xq, TEAL)):
            jit = pos + rng.uniform(-0.14, 0.14, size=vals.size)
            ax_r.scatter(jit, vals, s=42, color=col, alpha=0.9,
                         edgecolors="white", linewidths=0.5, zorder=4)
        ax_r.set_yscale("log")
        ax_r.set_xticks([0, 1])
        ax_r.set_xticklabels([r"raw $\hat{\mathbf{d}}$", "discrete QGT"])
        ax_r.set_xlim(-0.55, 1.55)
        ax_r.set_ylabel(r"$\|E(x(R\theta))-E(x(\theta))\|_2$")
        sym = j1c.get("symmetry") or {}
        md = _num(sym.get("mean_shift_dhat"))
        mq = _num(sym.get("mean_shift_qgt"))
        _pill(ax_r, 0.97, 0.78,
              f"raw $\\hat{{\\mathbf{{d}}}}$: mean shift {md:.2f}\n"
              f"discrete QGT: shift {mq:.2g} (exact)",
              ha="right", va="top")
        _title(ax_r, r"$R_z(\pi)$ orbital-basis rotation")
        _clean(ax_r)
        return _save(fig, out_dir, "s12_nyquist_and_so3.pdf")


def fig_s13(data_dir: Path, out_dir: Path) -> Path:
    arms = ("random", "baseline_32", "nyquist_33", "qgt_33")
    arm_data = {a: _collect_arm(data_dir, a) for a in arms}

    with mpl.rc_context(SLIDE_RC):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.5, 2.95),
                                         layout="constrained")
        budgets = sorted({c for a in arms for s in arm_data[a]
                          for c in s["series"] if c <= 300_000})
        ymax, final_med = 1.0, {}
        for arm in arms:
            col, mk, lab = ARM_STYLE[arm]
            xs, med, lo_a, hi_a = [], [], [], []
            for b in budgets:
                vals = [s["series"][b] for s in arm_data[arm] if b in s["series"]]
                if vals:
                    xs.append(b)
                    med.append(float(np.median(vals)))
                    lo_a.append(float(np.min(vals)))
                    hi_a.append(float(np.max(vals)))
            ax_l.fill_between(xs, lo_a, hi_a, color=col, alpha=0.15, lw=0, zorder=1)
            ax_l.plot(xs, med, color=col, marker=mk, ms=6, lw=LW,
                      mfc="white" if arm == "random" else col,
                      label=lab, zorder=3)
            final_med[arm] = med[-1]
            ymax = max(ymax, float(np.max(hi_a)))
        ax_l.set_xscale("log")
        ax_l.set_xticks([1_000, 10_000, 100_000, 300_000])
        ax_l.set_xticklabels([r"$10^3$", r"$10^4$", r"$10^5$", r"$3\times10^5$"])
        ax_l.set_xlim(900, 330_000)
        ax_l.set_ylim(0, ymax * 1.22 + 0.5)
        ax_l.set_xlabel("Hamiltonian evaluations")
        ax_l.set_ylabel("Distinct Chern sectors")
        _legend(ax_l, "upper left", handlelength=1.6)
        _pill(ax_l, 0.97, 0.04,
              f"even $32^2$: {final_med['baseline_32']:.0f} vs random "
              f"{final_med['random']:.0f}",
              ha="right", va="bottom")
        _title(ax_l, "Chern sectors vs evaluation budget")
        _clean(ax_l)

        rare = rare_sector_table(data_dir, arms=arms)
        rows = rare["buckets"]
        n_arm = len(arms)
        bar_h = min(0.20, 0.78 / n_arm)
        for bi, row in enumerate(rows):
            y0 = len(rows) - 1 - bi
            fracs = [row["arms"].get(a, {}).get("mean_fraction") for a in arms]
            all_full = bool(fracs) and all(f is not None and f >= 0.995 for f in fracs)
            for ai, arm in enumerate(arms):
                frac = fracs[ai]
                y = y0 + (ai - (n_arm - 1) / 2.0) * (bar_h + 0.025)
                if frac is None:
                    continue
                col = ARM_STYLE[arm][0]
                ax_r.barh(y, frac, height=bar_h, color=col, edgecolor="none",
                          zorder=3)
                if not all_full:
                    ax_r.text(frac + 0.02, y, f"{frac:.0%}", va="center",
                              ha="left", fontsize=9.0, color=col,
                              fontweight="bold")
            if all_full:
                ax_r.text(1.02, y0, "all 100%", va="center", ha="left",
                          fontsize=9.5, color="#444444", fontweight="bold")
            if row["n_sectors"] == 0:
                ax_r.text(0.015, y0, "no sectors", va="center", ha="left",
                          fontsize=9.0, style="italic", color="#777777")
        ax_r.set_yticks([len(rows) - 1 - i for i in range(len(rows))])
        ax_r.set_yticklabels([f"{r['label']} (n={r['n_sectors']})" for r in rows],
                             fontsize=9.0)
        ax_r.set_xlim(0, 1.28)
        ax_r.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax_r.xaxis.set_major_formatter(
            mpl.ticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax_r.set_xlabel(r"Fraction of bin discovered at $3\times10^5$")
        _title(ax_r, r"Rare sectors by $p(C)$ decade")
        _clean(ax_r)
        return _save(fig, out_dir, "s13_chern50_curves.pdf")


def fig_s14(data_dir: Path, out_dir: Path) -> Path:
    spec = [
        ("baseline_32", "even $32^2$", BLUE),
        ("nyquist_33", "odd $33^2$", GOLD),
        ("ctrl_even_34", "even $34^2$ (TRIM)", TEAL),
        ("ctrl_frozen16_32", r"$32^2$ ($a_{16}=b_{16}=0$)", CHARCOAL),
    ]
    tick_labels = ["even\n$32^2$", "odd\n$33^2$", "even $34^2$\n(TRIM)",
                   r"$32^2$" + "\n" + r"($a_{16}=b_{16}=0$)"]
    medians, rmss = [], []
    for arm, _, _ in spec:
        seeds = _collect_arm(data_dir, arm)
        medians.append(float(np.median(
            [s["series"][300_000] for s in seeds if 300_000 in s["series"]])))
        rmss.append(float(np.mean(
            [s["a16_b16_rms"] for s in seeds if s["a16_b16_rms"] is not None])))
    rnd = _collect_arm(data_dir, "random")
    rnd_med = float(np.median(
        [s["series"][300_000] for s in rnd if 300_000 in s["series"]]))
    colors = [c for _, _, c in spec]
    xg = np.arange(len(spec), dtype=float)

    with mpl.rc_context(SLIDE_RC):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.5, 2.85),
                                         layout="constrained")
        bars = ax_l.bar(xg, medians, width=0.62, color=colors, zorder=3)
        for rect, v in zip(bars, medians):
            ax_l.text(rect.get_x() + rect.get_width() / 2, v + 5, f"{v:.0f}",
                      ha="center", va="bottom", fontsize=10.5,
                      fontweight="bold", color=INK)
        ax_l.axhline(rnd_med, color=GREY, ls="--", lw=1.4, zorder=2,
                     label=f"isotropic random ({rnd_med:.0f})")
        _legend(ax_l, "upper right")
        ax_l.set_xticks(xg)
        ax_l.set_xticklabels(tick_labels, fontsize=8.8)
        ax_l.set_ylim(0, 215)
        ax_l.set_ylabel("Median Chern sectors")
        _title(ax_l, r"Median sectors at $3\times10^5$")
        _clean(ax_l)

        bars = ax_r.bar(xg, rmss, width=0.62, color=colors, zorder=3)
        for rect, v in zip(bars, rmss):
            ax_r.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}",
                      ha="center", va="bottom", fontsize=10.5,
                      fontweight="bold", color=INK)
        ax_r.set_xticks(xg)
        ax_r.set_xticklabels(tick_labels, fontsize=8.8)
        ax_r.set_ylim(0, 0.35)
        ax_r.set_ylabel(r"$\mathrm{RMS}(a_{16},\,b_{16})$")
        _title(ax_r, r"Harmonic $n=16$ amplitude")
        _clean(ax_r)
        return _save(fig, out_dir, "s14_nyquist_causal.pdf")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=root / "data")
    ap.add_argument("--out-dir", type=Path, default=root / "slides" / "figures")
    args = ap.parse_args()

    builders = [fig_s04, fig_s05, fig_s06, fig_s07, fig_s09,
                fig_s10, fig_s11, fig_s12, fig_s13, fig_s14]
    written = [fn(args.data_dir, args.out_dir) for fn in builders]
    for p in written:
        print(f"wrote {p} ({p.stat().st_size} bytes)")
    print(f"done: {len(written)} figures")


if __name__ == "__main__":
    main()

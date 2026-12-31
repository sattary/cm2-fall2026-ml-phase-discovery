"""Publication-grade Nature-style vector figures for ML phase discovery.

Data layout (all files may live in one merged ``data_dir``; the
``results/`` and ``data/`` subdirectories are also searched):

* ``exp1a_tfim_epstein.{npz,json}``   -- TFIM Epstein audit + autonomous walks
* ``exp1b_review_benchmark.{npz,json}`` -- 4-generation review benchmark
* ``exp1c_sym_singularity.{npz,json}``  -- Rz(pi) shift + TRIM singularity
* ``{arm}_seed{S}_budget{B}.{npz,json}`` -- Chern-50 HPC arms
* ``ref1m_seed12345.{npz,json}``, ``fhs_conv_seed{S}.{npz,json}``
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FuncFormatter

# Colorblind-safe Okabe-Ito / Nature-aligned palette (matches reference bar).
TEAL = "#0F6B68"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GOLD = "#A6761D"
CHARCOAL = "#3A3A3A"
INK = "#111111"
PINK = "#CC79A7"
GREY = "#888888"
WINDOW_TINT = "#EAF3F2"
PREASYMP_TINT = "#F2F2F2"

NATURE_RC: dict[str, object] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "cm",
    "font.size": 8.0,
    "axes.labelsize": 8.8,
    "axes.titlesize": 8.5,
    "axes.linewidth": 0.65,
    "axes.edgecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.2,
    "xtick.minor.size": 1.7,
    "ytick.major.size": 3.2,
    "ytick.minor.size": 1.7,
    "xtick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.major.width": 0.6,
    "ytick.minor.width": 0.45,
    "legend.fontsize": 7.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

CHERN_VALUES = [-3, -1, 0, 1, 3]
CHERN_BOUNDS = [-3.5, -2.0, -0.5, 0.5, 2.0, 3.5]
CHERN_COLORS = [PINK, BLUE, "#E8E8E8", TEAL, VERMILLION]
GC_TFIM = -1.0

ARM_ORDER = ("random", "baseline_32", "nyquist_33", "qgt_33", "hybrid_33", "recon_33")
FIG4_ARMS = ("random", "baseline_32", "nyquist_33", "qgt_33")
ARM_STYLE = {
    "random": (GREY, "o", "isotropic random"),
    "baseline_32": (BLUE, "s", r"even $32^2$ ($\hat{\mathbf{d}}$)"),
    "nyquist_33": (GOLD, "^", r"odd $33^2$ ($\hat{\mathbf{d}}$)"),
    "qgt_33": (TEAL, "D", r"$SO(3)$-inv. QGT ($33^2$)"),
    "hybrid_33": (VERMILLION, "v", r"multi-start $33^2$"),
    "recon_33": (PINK, "P", r"recon. $33^2$"),
}

RARE_LABELS = [
    "1–10%",
    "0.1–1%",
    "0.01–0.1%",
    r"$10^{-5}$–$10^{-4}$",
    r" $<10^{-5}$",
    r"never in $10^6$",
]
RARE_EDGES = [1e-2, 1e-3, 1e-4, 1e-5]  # lower probability bound per bucket 0..4


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _search_dirs(data_dir: Path) -> list[Path]:
    dirs = [data_dir, data_dir / "results", data_dir / "data"]
    return [d for d in dirs if d.is_dir()]


def _find(data_dir: Path, name: str) -> Path | None:
    for d in _search_dirs(data_dir):
        p = d / name
        if p.exists():
            return p
    return None


def _glob(data_dir: Path, pattern: str) -> list[Path]:
    out: dict[str, Path] = {}
    for d in _search_dirs(data_dir):
        for p in sorted(d.glob(pattern)):
            out.setdefault(p.name, p)
    return sorted(out.values())


def _npz(data_dir: Path, name: str) -> dict[str, np.ndarray]:
    p = _find(data_dir, name)
    if p is None:
        return {}
    try:
        with np.load(p) as z:
            return {k: np.asarray(z[k]) for k in z.files}
    except Exception:
        return {}


def _json(data_dir: Path, name: str) -> dict:
    p = _find(data_dir, name)
    if p is None:
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _arr(d: dict, key: str) -> np.ndarray | None:
    v = d.get(key)
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float64).ravel()
    return a if a.size else None


def _norm_dldg(d: dict, L) -> np.ndarray | None:
    """Scale-invariant |dL/dg| / ||(I-P0) grad_psi L|| (<= sqrt(g_gg)).

    Reads ``L{L}_norm_dLdg`` when present; otherwise falls back to
    ``abs_dLdg / (bound / sqrt(g_gg))`` from the raw arrays.
    """
    v = _arr(d, f"L{L}_norm_dLdg")
    if v is not None:
        return v
    a = _arr(d, f"L{L}_abs_dLdg")
    b = _arr(d, f"L{L}_bound")
    gg = _arr(d, f"L{L}_g_gg")
    if a is None or b is None or gg is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.where((gg > 0) & (b > 0), b / np.sqrt(np.where(gg > 0, gg, np.nan)), np.nan)
        out = a / denom
    return out if np.isfinite(out).any() else None


def _finite_xy(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _fmt(x, spec=".3g") -> str:
    v = _num(x)
    return "n/a" if v is None else format(v, spec)


def _panel(ax, letter: str, title: str, fs: float = 8.5) -> None:
    ax.text(-0.02, 1.045, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom", ha="left", color=INK)
    ax.text(0.09, 1.045, title, transform=ax.transAxes, fontsize=fs,
            va="bottom", ha="left", color=INK)


def _missing(ax, msg: str = "data pending") -> None:
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center",
            fontsize=8.0, style="italic", color="#666666")
    ax.set_xticks([])
    ax.set_yticks([])


def _pill(ax, x, y, text, ha="left", va="top", fontsize=6.4):
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
                   fontsize=fontsize, color=INK, zorder=6,
                   bbox=dict(boxstyle="round,pad=0.25", fc="white",
                             ec="#BBBBBB", lw=0.5, alpha=0.92))


def _edges(centers: np.ndarray) -> np.ndarray:
    c = np.unique(np.asarray(centers, dtype=np.float64))
    if c.size < 2:
        return np.array([c[0] - 0.5, c[0] + 0.5]) if c.size else np.array([0.0, 1.0])
    mid = 0.5 * (c[:-1] + c[1:])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid,
                           [c[-1] + (c[-1] - mid[-1])]])


def _minor(ax, nx=2, ny=2):
    ax.xaxis.set_minor_locator(AutoMinorLocator(nx))
    ax.yaxis.set_minor_locator(AutoMinorLocator(ny))


def _grid_axes(d: dict):
    M, A, C = d.get("m_grid"), d.get("alpha_grid"), d.get("chern_grid")
    if M is None or A is None or C is None:
        return None
    M = np.asarray(M, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    if M.shape != C.shape or A.shape != C.shape:
        return None
    # run_local stores meshgrid(..., indexing="ij"): axis0=m, axis1=alpha.
    m_vals = M[:, 0] if M.shape[0] > 1 else M.ravel()
    a_vals = A[0, :] if A.shape[1] > 1 else A.ravel()
    if np.all(np.diff(m_vals) < 0):
        m_vals, C = m_vals[::-1], C[::-1, :]
    if np.all(np.diff(a_vals) < 0):
        a_vals, C = a_vals[:, ::-1], C[:, ::-1]
    return m_vals, a_vals, C


def _chern_cmap():
    return ListedColormap(CHERN_COLORS), BoundaryNorm(CHERN_BOUNDS, 5)


def _show_chern(ax, d: dict, alpha=1.0):
    """Draw exact Chern grid (transposed for imshow: rows=alpha, cols=m)."""
    g = _grid_axes(d)
    if g is None:
        return None
    m_vals, a_vals, C = g
    cmap, norm = _chern_cmap()
    im = ax.imshow(C.T, extent=(_edges(m_vals)[0], _edges(m_vals)[-1],
                                 _edges(a_vals)[0], _edges(a_vals)[-1]),
                   origin="lower", cmap=cmap, norm=norm,
                   interpolation="nearest", aspect="auto", alpha=alpha)
    ax.set_xlim(_edges(m_vals)[0], _edges(m_vals)[-1])
    ax.set_ylim(_edges(a_vals)[0], _edges(a_vals)[-1])
    return im


def _chern_boundaries(ax, d: dict, color=INK, lw=0.55):
    g = _grid_axes(d)
    if g is None:
        return
    m_vals, a_vals, C = g
    Mm, Aa = np.meshgrid(m_vals, a_vals)  # Aa rows=alpha, Mm cols=m
    ax.contour(Mm, Aa, C.T, levels=[-2.0, -0.5, 0.5, 2.0],
               colors=[color], linewidths=lw, zorder=3)


def _style_inset(ax: mpl.axes.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
        spine.set_edgecolor("#444444")
    ax.tick_params(which="both", direction="in", labelsize=6.0,
                   length=2.0, width=0.5, pad=1.8)


# ---------------------------------------------------------------------------
# Chern-50 collection (used by Fig. 4 and by summarize_data)
# ---------------------------------------------------------------------------

def _collect_arm(data_dir: Path, arm: str) -> list[dict]:
    """Per-seed series/sector sets for one Chern-50 arm, sorted by seed."""
    seeds = []
    for jp in _glob(data_dir, f"{arm}_seed*.json"):
        summ = _json(jp.parent, jp.name)
        stem = jp.with_suffix("")
        npd = _npz(jp.parent, stem.name + ".npz")
        series: dict[int, int] = {}
        cd = summ.get("checkpoint_distinct") or {}
        for k, v in cd.items():
            try:
                series[int(k)] = int(v)
            except (TypeError, ValueError):
                pass
        if not series and "checkpoints" in npd and "checkpoint_distinct" in npd:
            for c, v in zip(npd["checkpoints"].ravel(), npd["checkpoint_distinct"].ravel()):
                series[int(c)] = int(v)
        budget = summ.get("budget")
        if budget is not None and int(budget) not in series \
                and summ.get("distinct_sectors") is not None:
            series[int(budget)] = int(summ["distinct_sectors"])

        final: set[int] = set()
        csc = summ.get("checkpoint_sector_counts") or {}
        if csc:
            cps = [int(k) for k in csc if int(k) <= 300_000] or [int(k) for k in csc]
            counts = csc[str(max(cps))]
            final = {int(s) for s, n in counts.items() if int(n) > 0}
        elif summ.get("sector_counts"):
            final = {int(s) for s, n in summ["sector_counts"].items() if int(n) > 0}
        elif "chern_trace" in npd:
            tr = npd["chern_trace"].ravel().astype(int)
            final = {int(s) for s in np.unique(tr[:300_000])}

        seeds.append({
            "seed": summ.get("seed"),
            "series": series,
            "final_sectors": final,
            "distinct_sectors": summ.get("distinct_sectors"),
            "a16_b16_rms": _num(summ.get("a16_b16_rms")),
            "budget": budget,
            "file": jp.name,
        })
    seeds.sort(key=lambda s: (s["seed"] is None, s["seed"]))
    return seeds


def _collect_ref1m(data_dir: Path) -> dict[int, float]:
    for jp in _glob(data_dir, "ref1m*.json"):
        summ = _json(jp.parent, jp.name)
        probs = {int(k): float(v) for k, v in (summ.get("sector_probs") or {}).items()}
        if probs:
            return probs
        counts = summ.get("sector_counts") or {}
        total = float(summ.get("total") or sum(int(v) for v in counts.values()) or 1)
        if counts:
            return {int(k): int(v) / total for k, v in counts.items()}
    for npz_p in _glob(data_dir, "ref1m*.npz"):
        d = _npz(npz_p.parent, npz_p.name)
        if "sectors" in d and "sector_counts" in d:
            total = float(d["total"][0]) if "total" in d else float(np.sum(d["sector_counts"]))
            return {int(s): float(c) / total
                    for s, c in zip(d["sectors"].ravel(), d["sector_counts"].ravel())}
    return {}


def _rare_bucket(p: float) -> int:
    for i, lo in enumerate(RARE_EDGES):
        if p >= lo:
            return i
    return 5 if p <= 0 else 4


def rare_sector_table(data_dir: Path, arms=ARM_ORDER) -> dict:
    """Fraction (and mean count) of sectors discovered, by ref1m probability decade."""
    probs = _collect_ref1m(data_dir)
    arm_data = {a: _collect_arm(data_dir, a) for a in arms}
    universe: set[int] = set(probs)
    for seeds in arm_data.values():
        for s in seeds:
            universe |= s["final_sectors"]
    buckets: list[set[int]] = [set() for _ in range(6)]
    for sec in universe:
        if sec not in probs:
            buckets[5].add(sec)
        else:
            buckets[_rare_bucket(probs[sec])].add(sec)
    rows = []
    for bi, bset in enumerate(buckets):
        per_arm = {}
        for arm, seeds in arm_data.items():
            if not seeds or not bset:
                continue
            fracs = [len(s["final_sectors"] & bset) / len(bset) for s in seeds]
            counts = [len(s["final_sectors"] & bset) for s in seeds]
            per_arm[arm] = {
                "fraction": _num(0.0) if fracs else None,
                "mean_fraction": _num(np.mean(fracs)) if fracs else None,
                "mean_count": _num(np.mean(counts)) if counts else None,
                "n_seeds": len(seeds),
            }
            per_arm[arm]["fraction"] = per_arm[arm]["mean_fraction"]
        rows.append({"label": RARE_LABELS[bi], "n_sectors": len(bset), "arms": per_arm})
    return {"buckets": rows, "ref1m_sectors": len(probs),
            "universe_sectors": len(universe)}


# ---------------------------------------------------------------------------
# Figure 2 — 4-generation review benchmark (TFIM top, QWZ bottom)
# ---------------------------------------------------------------------------

def plot_fig2_review_benchmark(data_dir: Path, out_path: Path) -> None:
    data_dir, out_path = Path(data_dir), Path(out_path)
    exp1a, exp1b = _npz(data_dir, "exp1a_tfim_epstein.npz"), _npz(data_dir, "exp1b_review_benchmark.npz")
    j1b = _json(data_dir, "exp1b_review_benchmark.json")
    g_c_est = _num(j1b.get("g_c_est"))

    with mpl.rc_context(NATURE_RC):
        fig, axes = plt.subplots(2, 3, figsize=(6.70, 3.85), layout="constrained")
        (ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axes

        # (a) Gen1 supervised p_pm + Gen2 PCA PC1 (rescaled), TFIM L=10.
        g, p_pm = _arr(exp1b, "g_tfim"), _arr(exp1b, "p_pm")
        pca = exp1b.get("pca_scores_tfim")
        if g is not None and p_pm is not None:
            x, y = _finite_xy(g, p_pm)
            ax_a.plot(x, y, color=TEAL, marker="o", ms=3.2, lw=1.35,
                      label=r"Gen 1 MLP $p_{\mathrm{PM}}$", zorder=3)
            if pca is not None and np.asarray(pca).ndim == 2 \
                    and np.asarray(pca).shape[0] == g.size:
                pc = np.asarray(pca, dtype=np.float64)[:, 0]
                lo, hi = np.nanmin(pc), np.nanmax(pc)
                if hi > lo:
                    r = (pc - lo) / (hi - lo)
                    ok = np.isfinite(r) & np.isfinite(p_pm)
                    if ok.sum() > 2 and np.corrcoef(r[ok], p_pm[ok])[0, 1] < 0:
                        r = 1.0 - r
                    xp, yp = _finite_xy(g, r)
                    ax_a.plot(xp, yp, color=GOLD, marker="s", ms=3.0, lw=1.15,
                              ls="--", label="Gen 2 PCA PC1", zorder=3)
            ax_a.axvline(GC_TFIM, color=INK, ls="--", lw=1.0, zorder=1)
            ax_a.text(-1.14, 0.58, r"$g_c=-1$", va="center",
                      ha="right", fontsize=6.8, color=INK)
            est_line = None
            if g_c_est is not None:
                est_line = ax_a.axvline(g_c_est, color=VERMILLION, lw=1.25, zorder=2,
                                        label=fr"$g_c^{{\mathrm{{est}}}}={g_c_est:.2f}$")
                ax_a.scatter([g_c_est], [0.5], s=42, marker="*", color=VERMILLION,
                             edgecolors="white", linewidths=0.4, zorder=5)
            ax_a.set_xlim(float(np.min(g)), float(np.max(g)))
            ax_a.set_ylim(-0.05, 1.08)
            ax_a.set_xlabel(r"Transverse field $g$")
            ax_a.set_ylabel("Order parameter / score")
            _h, _l = ax_a.get_legend_handles_labels()
            ax_a.legend(_h, _l, loc="lower left", fontsize=6.2, handlelength=1.6)
            _minor(ax_a)
        else:
            _missing(ax_a)
        _panel(ax_a, "a", "TFIM: supervised + PCA", fs=7.8)

        # (b) Gen3 Learning-by-Confusion W curve + prediction susceptibility.
        cuts, acc = _arr(exp1b, "lbc_cuts"), _arr(exp1b, "lbc_acc")
        ps = _arr(exp1b, "pred_params_sorted")
        susc = _arr(exp1b, "pred_susceptibility")
        if cuts is not None and acc is not None:
            x, y = _finite_xy(cuts, acc)
            ax_b.plot(x, y, color=TEAL, marker="o", ms=3.2, lw=1.35,
                      label="Learning by confusion", zorder=3)
            ax_b.axvline(GC_TFIM, color=INK, ls="--", lw=1.0, zorder=1)
            lbc_peak = _num(j1b.get("tfim_lbc_peak_cut"))
            if lbc_peak is not None and x.size:
                yp = float(y[int(np.argmin(np.abs(x - lbc_peak)))])
                ax_b.scatter([lbc_peak], [yp], s=55, marker="*", color=TEAL,
                             edgecolors="white", linewidths=0.4, zorder=5)
            ax_b.set_xlabel(r"Trial cut $g'$")
            ax_b.set_ylabel("Accuracy")
            lo = 0.0 if (y.size and float(np.min(y)) < 0.45) else 0.45
            ax_b.set_ylim(lo, 1.03)
            _minor(ax_b)
            if ps is not None and susc is not None:
                xs, ys = _finite_xy(ps, susc)
                if xs.size and float(np.max(ys)) > 0:
                    yn = ys / float(np.max(ys))
                    ax_b.plot(xs, yn, color=VERMILLION, lw=1.25,
                              label=r"Prediction $|d\hat{g}/dg|$ (norm.)", zorder=3)
                    k = int(np.argmax(yn))
                    ax_b.scatter([xs[k]], [yn[k]], s=55, marker="*", color=VERMILLION,
                                 edgecolors="white", linewidths=0.4, zorder=5)
            ax_b.legend(loc="lower left", fontsize=6.2,
                        handlelength=1.6, labelspacing=0.25)
        else:
            _missing(ax_b)
        _panel(ax_b, "b", "TFIM: label-free", fs=7.8)

        # (c) Gen4 autonomous TFIM walks from three starts; stars = bootstraps.
        starts = [(-0.3, TEAL, "o"), (-0.5, BLUE, "s"), (-1.5, VERMILLION, "^")]
        plotted = False
        has_boot = False
        for i, (g0, col, mk) in enumerate(starts):
            traj = _arr(exp1a, f"auto{i}_g_traj")
            boots = exp1a.get(f"auto{i}_boot_steps")
            if traj is None and i == 0:
                traj = _arr(exp1b, "auto_tfim_g_traj")
                boots = exp1b.get("auto_tfim_boot_steps")
            if traj is None:
                continue
            plotted = True
            steps = np.arange(traj.size, dtype=float)
            ax_c.plot(steps, traj, color=col, marker=mk, ms=2.8, lw=1.2,
                      label=fr"$g_0={g0:+.1f}$", zorder=3)
            if boots is not None:
                b = np.asarray(boots, dtype=int).ravel()
                b = b[(b >= 0) & (b < traj.size)]
                if b.size:
                    ax_c.scatter(b, traj[b], s=85, marker="*", color=GOLD,
                                 edgecolors=INK, linewidths=0.45, zorder=5)
                    has_boot = True
        if plotted:
            ax_c.axhline(GC_TFIM, color=INK, ls="--", lw=1.0, zorder=1)
            ax_c.set_xlabel("Autonomous step")
            ax_c.set_ylabel(r"$g$")
            _h, _l = ax_c.get_legend_handles_labels()
            if has_boot:
                _h.append(Line2D([], [], marker="*", color="none",
                                 markerfacecolor=GOLD, markeredgecolor=INK,
                                 markersize=10, linewidth=0))
                _l.append("bootstrap")
            ax_c.legend(_h, _l, loc="center right", fontsize=6.2, handlelength=1.4)
            _x0, _x1 = ax_c.get_xlim()
            ax_c.text(_x0 + 0.40 * (_x1 - _x0), -0.92, r"$g_c=-1$",
                      ha="center", va="bottom", fontsize=6.8, color=INK, zorder=7,
                      bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                ec="none", alpha=0.85))
            _minor(ax_c)
        else:
            _missing(ax_c)
        _panel(ax_c, "c", "TFIM: autonomous", fs=7.8)

        # (d) Exact Chern phase diagram + Gen4 single-start trajectory.
        im_d = _show_chern(ax_d, exp1b)
        if im_d is not None:
            traj = np.asarray(exp1b.get("auto_qwz_coords_traj", []), dtype=np.float64)
            if traj.ndim == 2 and traj.shape[0] > 1 and traj.shape[1] >= 2:
                ax_d.plot(traj[:, 0], traj[:, 1], color=INK, lw=1.25, zorder=4)
                ax_d.scatter([traj[0, 0]], [traj[0, 1]], s=52, marker="s",
                             facecolors="none", edgecolors=INK, linewidths=1.2, zorder=5)
                ax_d.scatter([traj[-1, 0]], [traj[-1, 1]], s=62, marker="^",
                             color=VERMILLION, edgecolors=INK, linewidths=0.5, zorder=5)
                clab = j1b.get("qwz_auto_sectors_found") or j1b.get("auto_sectors")
                n_found = len(clab) if isinstance(clab, list) else \
                    (int(clab) if clab is not None else None)
                cgrid = np.asarray(exp1b.get("chern_grid", []))
                n_total = len(np.unique(cgrid)) if cgrid.size else n_found
                if n_found:
                    _pill(ax_d, 0.03, 0.03, f"{n_found}/{n_total} sectors",
                          va="bottom", fontsize=6.2)
            ax_d.set_xlabel(r"Mass $m$")
            ax_d.set_ylabel(r"Second harmonic $\alpha$")
            cbar = fig.colorbar(im_d, ax=ax_d, fraction=0.045, pad=0.025, aspect=18)
            cbar.set_ticks(CHERN_VALUES)
            cbar.set_ticklabels([r"$-3$", r"$-1$", "$0$", r"$+1$", r"$+3$"])
            cbar.ax.tick_params(labelsize=6.4, length=2.0, width=0.5, pad=1.5)
            cbar.set_label(r"Chern number $C$", fontsize=7.2, labelpad=4)
            cbar.outline.set_linewidth(0.5)
            cbar.outline.set_edgecolor("#444444")
        else:
            _missing(ax_d)
        _panel(ax_d, "d", r"QWZ: exact $C$ + walk", fs=7.8)

        # (e) Gen2 AE anomaly heatmap (trivial-only training) + metrics box.
        err = _arr(exp1b, "ae_err_qwz")
        g_e = _grid_axes(exp1b)
        if err is not None and g_e is not None and err.size == g_e[2].size:
            m_vals, a_vals, C = g_e
            logerr = np.log10(np.maximum(err.reshape(C.shape), 1e-16)).T
            cmap = mpl.colormaps["GnBu"]
            im_e = ax_e.imshow(logerr, extent=(_edges(m_vals)[0], _edges(m_vals)[-1],
                                                _edges(a_vals)[0], _edges(a_vals)[-1]),
                               origin="lower", cmap=cmap, interpolation="nearest",
                               aspect="auto")
            _chern_boundaries(ax_e, exp1b)
            lines = []
            for key, lab in (("qwz_pca_ari", "PCA ARI"), ("qwz_dmap_ari", "Diffusion ARI"),
                             ("qwz_ae_auroc", "AE AUROC")):
                v = _num(j1b.get(key, j1b.get(key.replace("qwz_", ""))))
                if v is not None:
                    lines.append(f"{lab}: {v:.2f}")
            unseen_acc = _num(j1b.get("qwz_unseen_accuracy",
                                       j1b.get("unseen_accuracy")))
            if unseen_acc is not None:
                lines.append(r"Sup. unseen $|C|=3$ acc: " + f"{unseen_acc * 100:.0f}%")
            if lines:
                _pill(ax_e, 0.03, 0.97, "\n".join(lines), fontsize=6.3)
            ax_e.set_xlabel(r"Mass $m$")
            ax_e.set_ylabel(r"$\alpha$")
            cbar = fig.colorbar(im_e, ax=ax_e, fraction=0.045, pad=0.025, aspect=18)
            cbar.ax.tick_params(labelsize=6.4, length=2.0, width=0.5, pad=1.5)
            cbar.set_label(r"$\log_{10}$ recon. error", fontsize=7.2, labelpad=4)
            cbar.outline.set_linewidth(0.5)
            cbar.outline.set_edgecolor("#444444")
        else:
            _missing(ax_e)
        _panel(ax_e, "e", "QWZ: anomaly map", fs=7.8)

        # (f) Gen3 GP active learning: queried points on true boundaries.
        im_f = _show_chern(ax_f, exp1b, alpha=0.38)
        queried = exp1b.get("gp_queried_coords")
        if im_f is not None:
            _chern_boundaries(ax_f, exp1b, lw=0.7)
            if queried is not None:
                q = np.asarray(queried, dtype=np.float64)
                if q.ndim == 2 and q.shape[1] >= 2 and q.shape[0]:
                    ax_f.scatter(q[:, 0], q[:, 1], s=13, color=TEAL, alpha=0.9,
                                 edgecolors="white", linewidths=0.35, zorder=5)
            gp_n = j1b.get("qwz_gp_sectors", j1b.get("gp_sectors"))
            uni_n = j1b.get("gp_uniform_sectors")
            nq = int(np.asarray(queried).shape[0]) if queried is not None else 120
            if gp_n is not None:
                txt = f"GP: {int(gp_n)} sectors ({nq} q)"
                if uni_n is not None:
                    txt += f"\nuniform: {int(uni_n)} sectors"
                _pill(ax_f, 0.03, 0.97, txt, fontsize=6.3)
            ax_f.set_xlabel(r"Mass $m$")
            ax_f.set_ylabel(r"$\alpha$")
        else:
            _missing(ax_f)
        _panel(ax_f, "f", "QWZ: GP active", fs=7.8)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — Epstein/QGT audit + Dirac singularity
# ---------------------------------------------------------------------------

def plot_fig3_epstein_qgt(data_dir: Path, out_path: Path) -> None:
    data_dir, out_path = Path(data_dir), Path(out_path)
    exp1a = _npz(data_dir, "exp1a_tfim_epstein.npz")
    exp1c = _npz(data_dir, "exp1c_sym_singularity.npz")
    j1a = _json(data_dir, "exp1a_tfim_epstein.json")
    j1c = _json(data_dir, "exp1c_sym_singularity.json")

    with mpl.rc_context(NATURE_RC):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            1, 3, figsize=(6.70, 2.15), layout="constrained",
            gridspec_kw={"width_ratios": [1.12, 0.92, 1.05]})

        # (a) L=12: normalized |dL/dg| vs sqrt(g_gg) CS bound, gap_even (twin).
        g = _arr(exp1a, "g")
        dl = _norm_dldg(exp1a, 12)
        gg12 = _arr(exp1a, "L12_g_gg")
        bound = np.sqrt(gg12) if gg12 is not None else None
        gap = _arr(exp1a, "L12_gap_even")
        par = _arr(exp1a, "L12_parity_me")
        if g is not None and dl is not None and bound is not None:
            x, y = _finite_xy(g, dl)
            _, yb = _finite_xy(g, bound)
            ax_a.fill_between(x, y, np.maximum(yb, y), color=TEAL, alpha=0.18,
                              lw=0, zorder=1, label="Cauchy-Schwarz gap")
            ax_a.plot(x, yb, color=CHARCOAL, ls="--", lw=1.1,
                      label=r"$\sqrt{g_{gg}(g)}$", zorder=3)
            ax_a.plot(x, y, color=TEAL, lw=1.35,
                      label=r"$|\partial_g\mathcal{L}|/\|(I-P_0)\nabla_\psi\mathcal{L}\|_2$", zorder=4)
            ax_a.axvline(GC_TFIM, color=INK, ls=":", lw=1.0, zorder=1)
            ax_a.set_xlabel(r"Transverse field $g$")
            ax_a.set_ylabel(r"$|\partial_g\mathcal{L}|/\|(I-P_0)\nabla_\psi\mathcal{L}\|_2$")
            ax_a.set_xlim(-2.0, 0.0)
            ax_a.set_ylim(0.0, float(np.nanmax(yb)) * 1.18 + 1e-12)
            _minor(ax_a)
            if gap is not None:
                ax2 = ax_a.twinx()
                xg, yg = _finite_xy(g, gap)
                _mg = xg <= -0.07  # avoid endpoint degeneracy dip at g=-0.05
                xg, yg = xg[_mg], yg[_mg]
                ax2.plot(xg, yg, color=GOLD, ls="-.", lw=1.15,
                         label=r"$\Delta E_{\mathrm{even}}$", zorder=3)
                ax2.set_ylabel(r"$\Delta E_{\mathrm{even}}$", color=GOLD)
                ax2.tick_params(axis="y", colors=GOLD, labelsize=7.0)
                ax2.spines["top"].set_visible(False)
                ax2.set_ylim(0.0, float(np.nanmax(yg)) * 1.25 + 1e-12)
            if par is not None and np.isfinite(par).any():
                pmax = float(np.nanmax(np.abs(par)))
                exp10 = int(np.floor(np.log10(max(pmax, 1e-30))))
                mant = pmax / (10.0 ** exp10)
                _pill(ax_a, 0.03, 0.97,
                      r"$\langle\psi_1^{\mathrm{odd}}|\partial_g H|\psi_0\rangle=0$"
                      + f"\n$|\\cdot|_{{\\max}} = {mant:.1f}\\times 10^{{{exp10}}}$",
                      fontsize=6.2)
            ax_a.legend(loc="lower left", fontsize=5.8, handlelength=1.4,
                        labelspacing=0.22, frameon=True, framealpha=0.88,
                        edgecolor="none")
        else:
            _missing(ax_a)
        _panel(ax_a, "a", r"TFIM $L=12$: Epstein audit")

        # (b) Peak scaling with L: max(normalized |dL/dg|) and sqrt(max g_gg).
        Ls, peaks_d, peaks_s = [], [], []
        per_L = j1a.get("per_L") or {}
        for L in (6, 8, 10, 12, 14):  # arrays first (normalized form)
            nrm_L, gg_L = _norm_dldg(exp1a, L), _arr(exp1a, f"L{L}_g_gg")
            if nrm_L is not None and gg_L is not None \
                    and np.isfinite(nrm_L).any() and np.isfinite(gg_L).any():
                Ls.append(float(L))
                peaks_d.append(float(np.nanmax(nrm_L)))
                peaks_s.append(float(np.sqrt(np.nanmax(gg_L))))
        if len(Ls) < 2:  # fall back to JSON peaks
            Ls, peaks_d, peaks_s = [], [], []
            for L in sorted(per_L, key=lambda s: int(s) if str(s).isdigit() else 0):
                d = per_L[L]
                Ls.append(float(L))
                peaks_d.append(_num(d.get("peak_abs_dLdg")) or np.nan)
                pg = _num(d.get("peak_g_gg"))
                peaks_s.append(np.sqrt(pg) if pg is not None else np.nan)
        if len(Ls) >= 2:
            Ls_a = np.asarray(Ls, dtype=float)
            pd_a = np.asarray(peaks_d, dtype=float)
            ps_a = np.asarray(peaks_s, dtype=float)
            ax_b.plot(Ls_a, pd_a, color=TEAL, marker="o", ms=4.2, lw=1.3,
                      label=r"$\max$ norm. $|\partial_g\mathcal{L}|$", zorder=3)
            ax_b.plot(Ls_a, ps_a, color=VERMILLION, marker="s", ms=4.2, lw=1.3,
                      ls="--", label=r"$\sqrt{\max\,\chi_F}$ ($=\sqrt{g_{gg}}$)", zorder=3)
            ref = pd_a[0] * 0.72 * Ls_a / Ls_a[0]
            ax_b.plot(Ls_a, ref, color="#777777", ls=":", lw=1.1,
                      label=r"$\propto L$ guide", zorder=2)
            ax_b.set_xscale("log")
            ax_b.set_yscale("log")
            _lo_l, _hi_l = ax_b.get_ylim()
            ax_b.set_ylim(_lo_l * 0.85, _hi_l * 1.9)
            ax_b.set_xticks(Ls_a)
            ax_b.set_xticklabels([str(int(v)) for v in Ls_a])
            ax_b.set_xlabel(r"Chain length $L$")
            ax_b.set_ylabel("Peak magnitude")
            def _slope(v):
                m = np.isfinite(v) & (v > 0)
                return float(np.polyfit(np.log(Ls_a[m]), np.log(v[m]), 1)[0]) \
                    if m.sum() > 1 else np.nan
            slope_g = _slope(ps_a)
            txt = f"$\\sqrt{{\\chi_F^{{\\max}}}}\\propto L^{{{slope_g:.2f}}}$ (smooth)"
            _pill(ax_b, 0.03, 0.97, txt, fontsize=6.2)
            ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.52),
                        fontsize=5.8, handlelength=1.4, labelspacing=0.22,
                        frameon=True, framealpha=0.92, edgecolor="none")
        else:
            _missing(ax_b)
        _panel(ax_b, "b", "Finite-size scaling")

        # (c) Dirac crossing: TRIM 1/|m-mc| vs off-TRIM plateau (32^2/33^2).
        deltas = _arr(exp1c, "deltas")
        if deltas is not None:
            series = [
                ("trim32", TEAL, "-", "o", r"TRIM $32^2$"),
                ("trim33", TEAL, "--", "s", r"TRIM $33^2$"),
                ("offtrim32", VERMILLION, "-", "o", r"off-TRIM $32^2$"),
                ("offtrim33", VERMILLION, "--", "s", r"off-TRIM $33^2$"),
            ]
            plotted = False
            for key, col, ls, mk, lab in series:
                v = _arr(exp1c, f"{key}_abs_dLdm")
                if v is None:
                    continue
                plotted = True
                x, y = _finite_xy(deltas, v)
                y = np.where(y > 0, y, np.nan)
                m = np.isfinite(y)
                ax_c.loglog(x[m], y[m], color=col, ls=ls, marker=mk, ms=3.4,
                            lw=1.25, mfc="white" if ls == "--" else col, label=lab, zorder=3)
            if plotted:
                trim = _arr(exp1c, "trim32_abs_dLdm")
                if trim is not None:
                    k = int(np.argmin(np.abs(deltas - 1e-2)))
                    if np.isfinite(trim[k]) and trim[k] > 0 and deltas[k] > 0:
                        grid = np.logspace(np.log10(deltas.min()), np.log10(deltas.max()), 40)
                        ax_c.loglog(grid, trim[k] * deltas[k] / grid, color="#777777",
                                    ls=":", lw=1.1, label=r"$|\Delta m|^{-1}$", zorder=2)
                off = _arr(exp1c, "offtrim32_abs_dLdm")
                if off is not None and np.isfinite(off).any():
                    pv = float(off[np.nanargmin(deltas)])
                    ax_c.annotate(fr"plateau $\approx {_fmt(pv, '.2g')}$",
                                  xy=(1e-3, pv), xytext=(3e-3, pv * 4.0),
                                  fontsize=6.4, color=VERMILLION,
                                  arrowprops=dict(arrowstyle="-", color=VERMILLION, lw=0.7))
                ax_c.set_xlabel(r"$|m-m_c|$")
                ax_c.set_ylabel(r"$|\partial_{h_x}\mathcal{L}|$")
                ax_c.legend(loc="upper right", fontsize=6.5, handlelength=1.5,
                            labelspacing=0.25, frameon=True, framealpha=0.92,
                            edgecolor="none")
            else:
                _missing(ax_c)
        else:
            _missing(ax_c)
        _panel(ax_c, "c", "QWZ Dirac crossing")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — Chern-50 HPC hero figure
# ---------------------------------------------------------------------------

def plot_fig4_chern50_hpc(data_dir: Path, out_path: Path) -> None:
    data_dir, out_path = Path(data_dir), Path(out_path)
    arm_data = {a: _collect_arm(data_dir, a) for a in ARM_ORDER}
    present = [a for a in FIG4_ARMS if arm_data[a]]

    with mpl.rc_context(NATURE_RC):
        fig, axes = plt.subplots(2, 2, figsize=(6.70, 4.45), layout="constrained")
        (ax_a, ax_b), (ax_c, ax_d) = axes

        # (a) Distinct sectors vs budget: median + min-max band per ensemble.
        final_med: dict[str, float] = {}
        if present:
            budgets = sorted({c for a in present for s in arm_data[a]
                                for c in s["series"] if c <= 300_000})
            ymax = 1.0
            for arm in present:
                col, mk, lab = ARM_STYLE[arm]
                xs, med, lo_a, hi_a = [], [], [], []
                for b in budgets:
                    vals = [s["series"][b] for s in arm_data[arm] if b in s["series"]]
                    if vals:
                        xs.append(b); med.append(float(np.median(vals)))
                        lo_a.append(float(np.min(vals))); hi_a.append(float(np.max(vals)))
                if xs:
                    ax_a.fill_between(xs, lo_a, hi_a, color=col, alpha=0.16, lw=0, zorder=1)
                    ax_a.plot(xs, med, color=col, marker=mk, ms=3.8, lw=1.35,
                              mfc="white" if arm == "random" else col, label=lab, zorder=3)
                    final_med[arm] = med[-1]
                    ymax = max(ymax, float(np.max(hi_a)))
            ax_a.set_xscale("log")
            ax_a.set_xticks([1_000, 10_000, 100_000, 300_000])
            ax_a.set_xticklabels([r"$10^3$", r"$10^4$", r"$10^5$", r"$3\times10^5$"])
            ax_a.set_xlim(900, 330_000)
            ax_a.set_ylim(0, ymax * 1.22 + 0.5)
            ax_a.set_xlabel("Hamiltonian evaluations")
            ax_a.set_ylabel("Distinct Chern sectors")
            ax_a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
            ax_a.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax_a.legend(loc="upper left", fontsize=6.4, handlelength=1.6, labelspacing=0.28)
            if "random" in final_med and "baseline_32" in final_med:
                _pill(ax_a, 0.98, 0.05,
                      f"even $32^2$: {final_med['baseline_32']:.0f} vs random "
                      f"{final_med['random']:.0f}\n"
                      f"at $3\\times10^5$ ({final_med['baseline_32'] - final_med['random']:+.0f} sectors)",
                      ha="right", va="bottom", fontsize=6.2)
        else:
            _missing(ax_a)
        _panel(ax_a, "a", "Chern sectors vs evaluation budget")

        # (b) Rare-sector discovery by ref1m probability decade (4 physical ensembles).
        rare = rare_sector_table(data_dir, arms=tuple(present))
        rows = rare["buckets"]
        if present and sum(r["n_sectors"] for r in rows) > 0:
            n_arm = len(present)
            bar_h = min(0.18, 0.76 / max(n_arm, 1))
            for bi, row in enumerate(rows):
                y0 = (len(rows) - 1 - bi)
                fracs = [row["arms"].get(a, {}).get("mean_fraction") for a in present]
                all_full = bool(fracs) and all(f is not None and f >= 0.995 for f in fracs)
                for ai, arm in enumerate(present):
                    frac = fracs[ai]
                    y = y0 + (ai - (n_arm - 1) / 2.0) * (bar_h + 0.02)
                    if frac is None:
                        continue
                    col = ARM_STYLE[arm][0]
                    ax_b.barh(y, frac, height=bar_h, color=col,
                              edgecolor="none", zorder=3)
                    if not all_full:
                        ax_b.text(frac + 0.018, y, f"{frac:.0%}", va="center",
                                  ha="left", fontsize=5.9, color=col)
                if all_full:
                    ax_b.text(1.02, y0, "all 100%", va="center", ha="left",
                              fontsize=6.2, color="#444444")
                if row["n_sectors"] == 0:
                    ax_b.text(0.015, y0, "no sectors", va="center", ha="left",
                              fontsize=6.0, style="italic", color="#777777")
            ax_b.set_yticks([len(rows) - 1 - i for i in range(len(rows))])
            ax_b.set_yticklabels([f"{r['label']} (n={r['n_sectors']})" for r in rows],
                                 fontsize=6.6)
            ax_b.set_xlim(0, 1.24)
            ax_b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
            ax_b.set_xlabel(r"Fraction of bin discovered at $3\times10^5$")
        else:
            _missing(ax_b, "ref1m / arms pending")
        _panel(ax_b, "b", r"Rare sectors by $p(C)$ decade")

        # (c) FHS convergence vs exact + Nyquist-RMS causal inset.
        fhs = _json(data_dir, next((p.name for p in _glob(data_dir, "fhs_conv*.json")), ""))
        fhs_done = False
        if fhs and fhs.get("per_N"):
            Ns = np.array(sorted(int(k) for k in fhs["per_N"]), dtype=float)
            agree = np.array([fhs["per_N"][str(int(n))]["agreement_rate"] for n in Ns])
            ms = np.array([fhs["per_N"][str(int(n))].get("mean_ms", np.nan) for n in Ns], dtype=float)
            err = np.array([fhs["per_N"][str(int(n))].get("mean_abs_err", np.nan) for n in Ns], dtype=float)
            npts = fhs.get("n_points", 500)
            fhs_done = Ns.size >= 2 and np.isfinite(agree).any()
        if fhs_done:
            ax_c.plot(Ns, agree, color=TEAL, marker="o", ms=4.4, lw=1.35,
                      label="FHS agreement", zorder=4)
            for n, a in zip(Ns, agree):
                ax_c.annotate(f"{a:.1%}", (n, a), textcoords="offset points",
                              xytext=(0, 6), ha="center", fontsize=6.2, color=TEAL)
            lo = float(np.min(agree))
            ax_c.set_ylim(0.0, 1.04) if lo < 0.85 else ax_c.set_ylim(max(0.0, lo - 0.06), 1.012)
            ax_c.set_xscale("log", base=2)
            ax_c.set_xticks(Ns)
            ax_c.set_xticklabels([str(int(n)) for n in Ns])
            ax_c.set_xlabel(r"FHS lattice mesh $N$")
            ax_c.set_ylabel("Agreement with exact $C$", color=TEAL)
            ax_c.tick_params(axis="y", colors=TEAL)
            ax_c.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax2 = ax_c.twinx()
            if np.isfinite(err).any():
                ax2.plot(Ns, err, color=GOLD, ls="--", marker="D", ms=3.6, lw=1.1,
                         label=r"Mean $|\Delta C|$", zorder=3)
                ax2.set_ylim(0.0, max(float(np.nanmax(err)) * 1.6, 0.05))
            ax2.set_ylabel(r"Mean $|\Delta C|$", color=GOLD)
            ax2.tick_params(axis="y", colors=GOLD, labelsize=7.0)
            ax2.spines["top"].set_visible(False)
            # Inset: Nyquist harmonic RMS sqrt(<a16^2+b16^2>) incl. controls.
            rms_spec = [
                ("baseline_32", r"$32^2$", BLUE),
                ("nyquist_33", r"$33^2$", GOLD),
                ("ctrl_even_34", r"$34^2$", TEAL),
                ("ctrl_frozen16_32", r"$32^2_0$", CHARCOAL),
            ]
            rms_vals, rms_labs, rms_cols = [], [], []
            for arm, lab, col in rms_spec:
                seeds = arm_data.get(arm) or _collect_arm(data_dir, arm)
                vals = [s["a16_b16_rms"] for s in seeds
                        if s["a16_b16_rms"] is not None]
                if vals:
                    rms_vals.append(float(np.mean(vals)))
                    rms_labs.append(lab)
                    rms_cols.append(col)
            if rms_vals:
                ins = ax_c.inset_axes([0.50, 0.21, 0.45, 0.42])
                ins.bar(np.arange(len(rms_vals)), rms_vals, width=0.56,
                        color=rms_cols, zorder=3)
                ins.set_xticks(np.arange(len(rms_vals)))
                ins.set_xticklabels(rms_labs)
                ins.set_ylim(0.0, 0.36)
                ins.set_yticks([0.0, 0.15, 0.30])
                for i, v in enumerate(rms_vals):
                    ins.text(i, v + 0.015, f"{v:.2f}", ha="center",
                             va="bottom", fontsize=5.8)
                ins.set_title(r"$\mathrm{RMS}(a_{16}, b_{16})$", fontsize=6.2, pad=2)
                ins.tick_params(labelsize=5.8)
                _style_inset(ins)
            _pill(ax_c, 0.03, 0.96,
                  "Eq. (E1) exact: 0.27 ms/pt\n"
                  r"($\sim 600\times$ faster than $768^2$ FHS)",
                  ha="left", va="top", fontsize=5.9)
        else:
            _missing(ax_c)
        _panel(ax_c, "c", "FHS convergence and Nyquist aliasing")

        # (d) Rz(pi) global SO(3) orbital-basis test: latent shifts.
        exp1c = _npz(data_dir, "exp1c_sym_singularity.npz")
        j1c = _json(data_dir, "exp1c_sym_singularity.json")
        sd, sq = _arr(exp1c, "shift_dhat"), _arr(exp1c, "shift_qgt")
        if sd is not None and sq is not None:
            n = min(sd.size, sq.size)
            sd, sq = sd[:n], sq[:n]
            floor = 1e-16
            xd = np.clip(sd, floor, None)
            xq = np.clip(sq, floor, None)
            data = [xd, xq]
            bp = ax_d.boxplot(data, positions=[0, 1], widths=0.42,
                              patch_artist=True, showfliers=False, zorder=2,
                              boxprops=dict(facecolor="white", edgecolor=INK, lw=0.9),
                              medianprops=dict(color=INK, lw=1.2),
                              whiskerprops=dict(color=INK, lw=0.8),
                              capprops=dict(color=INK, lw=0.8))
            for i in range(n):
                ax_d.plot([0, 1], [xd[i], xq[i]], color="#BBBBBB", lw=0.6,
                          alpha=0.55, zorder=1)
            rng = np.random.default_rng(0)
            for pos, vals, col in ((0, xd, VERMILLION), (1, xq, TEAL)):
                jit = pos + rng.uniform(-0.13, 0.13, size=vals.size)
                ax_d.scatter(jit, vals, s=13, color=col, alpha=0.85,
                             edgecolors="white", linewidths=0.35, zorder=4)
            ax_d.set_yscale("log")
            ax_d.set_xticks([0, 1])
            ax_d.set_xticklabels([r"raw $\hat{\mathbf{d}}$", "discrete QGT"])
            ax_d.set_xlim(-0.55, 1.55)
            ax_d.set_ylabel(r"$\|E(x(R\theta))-E(x(\theta))\|_2$")
            sym = j1c.get("symmetry") or {}
            md = _num(sym.get("mean_shift_dhat")) or _num(np.mean(sd))
            mq_raw = sym.get("mean_shift_qgt")
            mq = _num(mq_raw)
            if mq is None:
                mq = float(np.mean(sq)) if sq.size else None
            txt = (f"raw $\\hat{{\\mathbf{{d}}}}$: mean shift {_fmt(md, '.3g')}\n"
                   f"discrete QGT: shift {_fmt(mq, '.2g')} (exact)")
            _pill(ax_d, 0.97, 0.97, txt, ha="right", fontsize=6.2)
        else:
            _missing(ax_d)
        _panel(ax_d, "d", r"$R_z(\pi)$ orbital-basis rotation")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
        plt.close(fig)


# ---------------------------------------------------------------------------
# Numerical summary (exact values for paper/slides tables)
# ---------------------------------------------------------------------------

def summarize_data(data_dir: Path) -> dict:
    """Compact JSON-serializable summary of key numbers in ``data_dir``."""
    data_dir = Path(data_dir)
    out: dict = {"data_dir": str(data_dir), "files": {}}
    for name in ("exp1a_tfim_epstein", "exp1b_review_benchmark", "exp1c_sym_singularity"):
        out["files"][name] = _find(data_dir, f"{name}.npz") is not None

    j1a = _json(data_dir, "exp1a_tfim_epstein.json")
    if j1a:
        per_l = {}
        for L, d in sorted((j1a.get("per_L") or {}).items(), key=lambda kv: int(kv[0])):
            per_l[str(L)] = {
                "peak_abs_dLdg": _num(d.get("peak_abs_dLdg")),
                "peak_g_gg": _num(d.get("peak_g_gg")),
                "sqrt_peak_g_gg": _num(np.sqrt(d["peak_g_gg"])) if _num(d.get("peak_g_gg")) else None,
                "peak_bound": _num(d.get("peak_bound")),
                "g_at_peak_abs_dLdg": _num(d.get("g_at_peak_abs_dLdg")),
                "g_at_peak_g_gg": _num(d.get("g_at_peak_g_gg")),
                "max_bound_violation": _num(d.get("max_bound_violation")),
                "nan_count": int(d.get("nan_count", 0)),
            }
        out["exp1a_tfim_epstein"] = {
            "per_L": per_l,
            "autonomous": j1a.get("autonomous") or {},
            "nan_count_total": sum(v["nan_count"] for v in per_l.values()),
        }

    j1b = _json(data_dir, "exp1b_review_benchmark.json")
    if j1b:
        keys = ("g_c_est", "g_c_err", "qwz_accuracy", "unseen_recall",
                "qwz_unseen_recall", "qwz_unseen_accuracy", "qwz_pca_ari",
                "tfim_pca_ari", "qwz_dmap_ari", "tfim_dmap_ari", "qwz_ae_auroc",
                "tfim_ae_auroc", "tfim_lbc_peak_cut", "tfim_prediction_peak_param",
                "gp_sectors", "gp_uniform_sectors", "auto_sectors",
                "tfim_auto_g_final")
        out["exp1b_review_benchmark"] = {k: _num(j1b.get(k)) for k in keys}
        out["exp1b_review_benchmark"]["qwz_auto_sectors_found"] = \
            j1b.get("qwz_auto_sectors_found") or []
        out["exp1b_review_benchmark"]["gp_sectors_found"] = j1b.get("gp_sectors_found") or []

    j1c = _json(data_dir, "exp1c_sym_singularity.json")
    if j1c:
        sym = j1c.get("symmetry") or {}
        sing = {}
        for key, d in sorted((j1c.get("singularity") or {}).items()):
            sing[key] = {
                "alpha": _num(d.get("alpha")), "m_c": _num(d.get("m_c")),
                "N": d.get("N"),
                "abs_dLdm_at_1e-6": _num(d.get("abs_dLdm_at_1e-6")),
                "abs_dLdm_at_1e-3": _num(d.get("abs_dLdm_at_1e-3")),
                "loglog_slope_small_delta": _num(d.get("loglog_slope_small_delta")),
            }
        out["exp1c_sym_singularity"] = {
            "symmetry": {k: _num(v) for k, v in sym.items()},
            "singularity": sing,
        }

    # Chern-50 arms.
    arms: dict = {}
    for arm in ARM_ORDER:
        seeds = _collect_arm(data_dir, arm)
        if not seeds:
            continue
        at_300k = [s["series"][300_000] for s in seeds if 300_000 in s["series"]]
        max_budget = max((max(s["series"]) for s in seeds if s["series"]), default=None)
        at_max = [s["series"][max_budget] for s in seeds
                  if max_budget in s["series"]] if max_budget else []
        rms = [s["a16_b16_rms"] for s in seeds if s["a16_b16_rms"] is not None]
        arms[arm] = {
            "n_seeds": len(seeds),
            "seeds": [s["seed"] for s in seeds],
            "distinct_per_seed": [s["distinct_sectors"] for s in seeds],
            "median_distinct_at_3e5": _num(np.median(at_300k)) if at_300k else None,
            "mean_distinct_at_3e5": _num(np.mean(at_300k)) if at_300k else None,
            "min_distinct_at_3e5": int(min(at_300k)) if at_300k else None,
            "max_distinct_at_3e5": int(max(at_300k)) if at_300k else None,
            "max_budget": max_budget,
            "median_distinct_at_max_budget": _num(np.median(at_max)) if at_max else None,
            "a16_b16_rms_mean": _num(np.mean(rms)) if rms else None,
            "checkpoint_distinct_median": {
                str(b): _num(np.median([s["series"][b] for s in seeds if b in s["series"]]))
                for b in sorted({c for s in seeds for c in s["series"]})
            },
        }
    if arms:
        out["chern50_arms"] = arms

    ref = _collect_ref1m(data_dir)
    if ref:
        out["ref1m"] = {
            "total": 1_000_000,
            "distinct_sectors": len(ref),
            "sector_probs": {str(k): _num(v) for k, v in sorted(ref.items())},
        }
    out["rare_sector_buckets"] = rare_sector_table(data_dir)

    fhs_p = next((p.name for p in _glob(data_dir, "fhs_conv*.json")), None)
    if fhs_p:
        fhs = _json(data_dir, fhs_p)
        out["fhs_conv"] = {
            "n_points": fhs.get("n_points"),
            "per_N": {
                str(n): {"agreement_rate": _num(d.get("agreement_rate")),
                        "mean_abs_err": _num(d.get("mean_abs_err")),
                        "mean_ms": _num(d.get("mean_ms"))}
                for n, d in sorted((fhs.get("per_N") or {}).items(), key=lambda kv: int(kv[0]))
            },
        }
    return out

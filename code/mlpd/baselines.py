"""Unified 4-generation ML phase-discovery review benchmark.

Gen 1 supervised (MLP), Gen 2 unsupervised embeddings/anomaly, Gen 3
label-free boundary/active methods, Gen 4 differentiable autonomous
discovery.  All functions are pure (inputs -> result dict), NumPy/sklearn
on CPU, and reuse the verified ``mlpd`` primitives (Epstein adjoint,
QWZ VJPs, NumPy autoencoder) instead of reimplementing them.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor

from .autonomous_np import MLPAutoencoderNP, trail_repulsion_and_grad
from .chern import chern_exact_chebyshev
from .qwz import (
    make_qwz_tables,
    qwz_dhat_forward,
    qwz_dhat_vjp,
    qwz_slice_theta,
)
from .tfim import tfim_epstein_adjoint, tfim_epstein_state, tfim_sparse_ops

__all__ = [
    "run_supervised_tfim",
    "run_supervised_qwz2d",
    "run_pca",
    "run_diffusion_maps",
    "run_ae_anomaly",
    "run_learning_by_confusion",
    "run_prediction_based",
    "run_gp_active_qwz2d",
    "run_autonomous_tfim",
    "run_autonomous_qwz2d",
]


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    return X.reshape(X.shape[0], -1)


def _quiet(fit):
    """Run a sklearn fit suppressing ConvergenceWarning only."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return fit()


def _kmeans_ari(scores, labels, seed: int = 0):
    labels = np.asarray(labels).ravel()
    uniq = np.unique(labels)
    if labels is None or uniq.size < 2:
        return float("nan"), np.zeros(len(labels), dtype=int)
    km = KMeans(n_clusters=int(uniq.size), n_init=10, random_state=int(seed)).fit(scores)
    return float(adjusted_rand_score(labels, km.labels_)), km.labels_


# ---------------------------------------------------------------------------
# Gen 1 — Supervised MLP
# ---------------------------------------------------------------------------

def run_supervised_tfim(g_vals, X, seed: int = 0, **kwargs):
    """MLP trained on deep SSB/PM only; ``p_pm(g)`` and crossing ``g_c``.

    Training ranges (spec): SSB ``g in [-0.4, -0.05]`` (label 0),
    PM ``g in [-1.95, -1.6]`` (label 1).  Falls back to the outer
    quartiles if either range is empty in the supplied grid.
    """
    g = np.asarray(g_vals, dtype=np.float64).ravel()
    X2 = _as_2d(X)
    if X2.shape[0] != g.shape[0]:
        raise ValueError("g_vals and X disagree on sample count")
    m_pm = (g >= -1.95) & (g <= -1.6)
    m_ssb = (g >= -0.4) & (g <= -0.05)
    if m_pm.sum() < 2 or m_ssb.sum() < 2:
        qs = np.quantile(g, [0.25, 0.75])
        m_pm, m_ssb = g <= qs[0], g >= qs[1]
    train = m_pm | m_ssb
    y_train = m_pm[train].astype(int)
    clf = MLPClassifier(
        hidden_layer_sizes=(32,), max_iter=500, random_state=int(seed)
    )
    _quiet(lambda: clf.fit(X2[train], y_train))
    proba = clf.predict_proba(X2)
    if 1 in list(clf.classes_):
        p_pm = proba[:, list(clf.classes_).index(1)]
    else:
        p_pm = np.zeros(len(g))
    pred = clf.predict(X2).astype(int)
    # g_c: linear-interpolated p_pm = 0.5 crossing along ascending g.
    order = np.argsort(g)
    gs, ps = g[order], p_pm[order]
    g_c = float(gs[int(np.argmin(np.abs(ps - 0.5)))])
    for i in range(len(gs) - 1):
        if (ps[i] - 0.5) * (ps[i + 1] - 0.5) <= 0 < (ps[i] - ps[i + 1]):
            if ps[i] != ps[i + 1]:
                g_c = float(gs[i] + (0.5 - ps[i]) * (gs[i + 1] - gs[i]) / (ps[i + 1] - ps[i]))
            break
    return {
        "g": g,
        "p_pm": p_pm,
        "proba": proba,
        "pred": pred,
        "g_c": g_c,
        "g_c_est": g_c,
        "train_mask": train,
        "train_accuracy": float(np.mean(pred[train] == y_train)) if train.any() else float("nan"),
        "clf": clf,
    }


def run_supervised_qwz2d(X, labels, m_vals, alpha_vals, seed: int = 0, **kwargs):
    """MLP trained only on the ``alpha = min`` slice, evaluated on all.

    ``unseen_recall`` is the fraction of unseen-sector points
    (``|C| = 3``, never a training class) predicted as ``sign(C)`` --
    i.e. flagged as the nearest seen nontrivial class.  True-class
    accuracy on that sector is identically zero and reported too.
    """
    X2 = _as_2d(X)
    y = np.asarray(labels).ravel()
    m = np.asarray(m_vals, dtype=np.float64).ravel()
    a = np.asarray(alpha_vals, dtype=np.float64).ravel()
    if not (X2.shape[0] == len(y) == len(m) == len(a)):
        raise ValueError("X, labels, m_vals, alpha_vals disagree on sample count")
    train = np.isclose(a, a.min())
    if np.unique(y[train]).size < 2:
        raise ValueError("alpha=min slice has <2 classes")
    clf = MLPClassifier(
        hidden_layer_sizes=(32,), max_iter=500, random_state=int(seed)
    )
    _quiet(lambda: clf.fit(X2[train], y[train]))
    pred = clf.predict(X2)
    unseen = np.abs(y) > np.max(np.abs(y[train]))
    unseen_recall = (
        float(np.mean(pred[unseen] == np.sign(y[unseen]))) if unseen.any() else float("nan")
    )
    return {
        "pred": pred,
        "labels": y,
        "accuracy": float(np.mean(pred == y)),
        "train_accuracy": float(np.mean(pred[train] == y[train])),
        "unseen_mask": unseen,
        "unseen_recall": unseen_recall,
        "unseen_accuracy": float(np.mean(pred[unseen] == y[unseen])) if unseen.any() else float("nan"),
        "train_mask": train,
        "clf": clf,
    }


# ---------------------------------------------------------------------------
# Gen 2 — Unsupervised embeddings / anomaly
# ---------------------------------------------------------------------------

def run_pca(X, labels=None, n_components: int = 2, seed: int = 0, **kwargs):
    X2 = _as_2d(X)
    k = int(min(n_components, min(X2.shape) - 1)) if min(X2.shape) > 1 else 1
    pca = PCA(n_components=max(1, k))
    scores = pca.fit_transform(X2)
    ari, pred = (float("nan"), None) if labels is None else _kmeans_ari(scores, labels, seed)
    return {
        "scores": scores,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "ari": ari,
        "pred": pred,
        "pca": pca,
    }


def run_diffusion_maps(X, labels=None, n_components: int = 4,
                       eps_quantile: float = 0.025, seed: int = 0, **kwargs):
    """Gaussian-kernel diffusion map (Rodriguez-Nieva & Scheurer 2019).

    ``K = exp(-D^2 / (2 eps))`` with ``eps`` the ``eps_quantile`` of the
    pairwise squared distances; symmetric normalisation
    ``D^{-1/2} K D^{-1/2}`` diagonalised by ``scipy.linalg.eigh``.
    Coordinates are the top nontrivial eigvecs scaled by eigenvalues.
    """
    X2 = _as_2d(X)
    sq = np.sum(X2 * X2, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X2 @ X2.T), 0.0)
    iu = np.triu_indices(X2.shape[0], k=1)
    eps = float(np.quantile(D2[iu], float(eps_quantile))) if iu[0].size else 1.0
    if not np.isfinite(eps) or eps <= 0.0:
        eps = float(np.median(D2[iu])) if iu[0].size else 1.0
    K = np.exp(-D2 / (2.0 * eps))
    d = np.sum(K, axis=1)
    dinv = 1.0 / np.sqrt(np.where(d > 0, d, 1.0))
    S = K * np.outer(dinv, dinv)
    S = 0.5 * (S + S.T)
    vals, vecs = scipy.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = int(min(n_components, X2.shape[0] - 1))
    coords = vecs[:, 1:k + 1] * vals[1:k + 1][None, :]
    ari, pred = (float("nan"), None) if labels is None else _kmeans_ari(coords, labels, seed)
    return {
        "coords": coords,
        "diffusion_coordinates": coords,
        "eigenvalues": vals,
        "eps": eps,
        "ari": ari,
        "pred": pred,
    }


def run_ae_anomaly(X_train_trivial, X_all, is_nontrivial, hidden: int = 32,
                   dz: int = 8, epochs: int = 400, seed: int = 0,
                   lr: float = 1e-3, **kwargs):
    """MSE autoencoder trained only on trivial points (Kottmann 2020).

    Returns per-point reconstruction error on ``X_all`` and its AUROC
    for separating nontrivial from trivial points.
    """
    Xtr = _as_2d(X_train_trivial)
    X2 = _as_2d(X_all)
    y = np.asarray(is_nontrivial).ravel().astype(bool)
    if X2.shape[0] != y.shape[0] or Xtr.shape[1] != X2.shape[1]:
        raise ValueError("shape mismatch between trivial train / all / labels")
    ae = MLPAutoencoderNP(X2.shape[1], hidden=int(hidden), dz=int(dz), seed=int(seed))
    ae.train(Xtr, loss_type="mse", epochs=int(epochs), lr=float(lr))
    Xhat, _, _ = ae.forward(X2)
    err = np.mean((X2 - Xhat) ** 2, axis=1)
    auroc = float(roc_auc_score(y, err)) if 0 < int(y.sum()) < len(y) else float("nan")
    return {"err": err, "recon_err": err, "auroc": auroc, "ae": ae}


# ---------------------------------------------------------------------------
# Gen 3 — Label-free boundary & active methods
# ---------------------------------------------------------------------------

def run_learning_by_confusion(params_1d, X_1d, cut_grid, seed: int = 0, **kwargs):
    """Learning by confusion (van Nieuwenburg et al. 2017).

    For each trial cut ``c`` the data are labelled by ``p > c`` and a
    logistic classifier is trained on all points; the training accuracy
    ``acc(c)`` is W-shaped with an interior peak at the true boundary.
    """
    p = np.asarray(params_1d, dtype=np.float64).ravel()
    X2 = _as_2d(X_1d)
    cuts = np.asarray(cut_grid, dtype=np.float64).ravel()
    acc = np.full(len(cuts), np.nan)
    for i, c in enumerate(cuts):
        y = (p > c).astype(int)
        if np.unique(y).size < 2:
            continue
        clf = LogisticRegression(max_iter=300)
        _quiet(lambda: clf.fit(X2, y))
        acc[i] = float(np.mean(clf.predict(X2) == y))
    peaks = np.array(
        [
            cuts[i]
            for i in range(1, len(cuts) - 1)
            if np.isfinite(acc[i]) and acc[i] >= acc[i - 1] and acc[i] >= acc[i + 1]
        ],
        dtype=np.float64,
    )
    if peaks.size:
        # Strongest interior local maximum.
        idx = [
            i for i in range(1, len(cuts) - 1)
            if np.isfinite(acc[i]) and acc[i] >= acc[i - 1] and acc[i] >= acc[i + 1]
        ]
        peak_cut = float(cuts[idx[int(np.argmax(acc[idx]))]])
    elif len(cuts) > 2:
        peak_cut = float(cuts[1:-1][int(np.nanargmax(acc[1:-1]))])
    else:
        peak_cut = float(cuts[int(np.nanargmax(acc))]) if len(cuts) else float("nan")
    return {
        "acc": acc,
        "accuracy": acc,
        "cut_grid": cuts,
        "cuts": cuts,
        "peak_cut": peak_cut,
        "peaks": peaks,
        "peak_cuts": peaks,
    }


def _smooth(y, window: int = 5):
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 3:
        return y.copy()
    w = int(min(window, len(y) if len(y) % 2 else len(y) - 1))
    if w < 3:
        return y.copy()
    pad = w // 2
    return np.convolve(np.pad(y, pad, mode="edge"), np.ones(w) / w, mode="valid")


def run_prediction_based(params_1d, X_1d, seed: int = 0, **kwargs):
    """Prediction-based susceptibility (Schafer & Lorch 2019).

    Ridge and MLP regressors predict the parameter ``p`` from ``X``;
    their mean prediction ``p_hat(p)`` is differentiated along the
    curve and ``|d p_hat/dp|`` (smoothed) peaks at critical points.
    """
    p = np.asarray(params_1d, dtype=np.float64).ravel()
    X2 = _as_2d(X_1d)
    ridge = Ridge(alpha=1.0)
    _quiet(lambda: ridge.fit(X2, p))
    mlp = MLPRegressor(hidden_layer_sizes=(32,), max_iter=500, random_state=int(seed))
    _quiet(lambda: mlp.fit(X2, p))
    p_hat = 0.5 * (ridge.predict(X2) + mlp.predict(X2))
    order = np.argsort(p)
    ps, ph = p[order], p_hat[order]
    susc = np.abs(_smooth(np.gradient(ph, ps), 5)) if len(ps) > 2 else np.zeros_like(ps)
    return {
        "p_hat": p_hat,
        "params_sorted": ps,
        "p_hat_sorted": ph,
        "susceptibility": susc,
        "chi": susc,
        "peak_param": float(ps[int(np.argmax(susc))]) if len(ps) else float("nan"),
        "ridge": ridge,
        "mlp": mlp,
    }


def run_gp_active_qwz2d(grid_pts, scalar_target, chern_grid, n_init: int = 15,
                        n_total: int = 120, seed: int = 0, **kwargs):
    """GP active learning on the 2D ``(m, alpha)`` plane.

    Starts from ``n_init`` random points, then repeatedly queries the
    unqueried point of maximum GP posterior std (RBF + WhiteKernel)
    until ``n_total`` queries.  ``uniform_sectors`` uses evenly-spaced
    grid indices at the same ``n_total`` budget.
    """
    pts = np.asarray(grid_pts, dtype=np.float64)
    y = np.asarray(scalar_target, dtype=np.float64).ravel()
    C = np.asarray(chern_grid).ravel()
    n = pts.shape[0]
    n_total = int(min(n_total, n))
    rng = np.random.default_rng(int(seed))
    queried = list(rng.choice(n, size=int(min(n_init, n_total)), replace=False).astype(int))
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * RBF(length_scale=np.ones(2), length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e-1))
    )

    def fit_gp(idx):
        gp = GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, random_state=int(seed)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(pts[idx], y[idx])
        return gp

    while len(queried) < n_total:
        gp = fit_gp(queried)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, std = gp.predict(pts, return_std=True)
        std = np.asarray(std, dtype=np.float64).copy()
        std[queried] = -np.inf
        queried.append(int(np.argmax(std)))
    gp = fit_gp(queried)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean, std = gp.predict(pts, return_std=True)
    qidx = np.asarray(queried, dtype=int)
    uidx = np.unique(np.round(np.linspace(0, n - 1, n_total)).astype(int))
    sectors = np.unique(C[qidx])
    uniform_sectors = np.unique(C[uidx])
    return {
        "queried_idx": qidx,
        "queried_coords": pts[qidx],
        "queried_pts": pts[qidx],
        "queried_chern": C[qidx],
        "posterior_mean": np.asarray(mean, dtype=np.float64),
        "posterior_std": np.asarray(std, dtype=np.float64),
        "mean": np.asarray(mean, dtype=np.float64),
        "std": np.asarray(std, dtype=np.float64),
        "sectors_found": sectors,
        "n_sectors_found": int(len(sectors)),
        "sectors": sectors,
        "uniform_sectors": uniform_sectors,
        "uniform_sectors_count": int(len(uniform_sectors)),
        "n_uniform_sectors": int(len(uniform_sectors)),
        "gp": gp,
    }


# ---------------------------------------------------------------------------
# Gen 4 — Differentiable autonomous discovery
# ---------------------------------------------------------------------------

def run_autonomous_tfim(L: int = 10, g0: float = -0.3, n_steps: int = 120,
                        n_init: int = 24, boot_samples: int = 12,
                        hidden: int = 64, dz: int = 10, ae_epochs: int = 300,
                        boot_epochs: int = 120, eta: float = 0.08,
                        seed: int = 0, stall_window: int = 8,
                        init_radius: float = 0.1, boot_radius: float = 0.15,
                        trail_w: float = 0.90, trail_s: float = 0.35,
                        **kwargs):
    """Differentiable autonomous TFIM walk in ``g``.

    An autoencoder (fidelity loss) is trained on ground states near the
    start; the pathfinder minimises ``-||z(g)-mu||^2`` in ``g`` with
    ``dL/dg`` from :func:`tfim_epstein_adjoint` (Adam descent), and on
    stall bootstraps fresh samples around ``g``, retrains, and resumes.
    """
    ops = tfim_sparse_ops(int(L))
    H_z, H_x, _ = ops
    rng = np.random.default_rng(int(seed))
    dim = 1 << int(L)

    def psi_at(gv):
        return tfim_epstein_state(int(L), float(gv), ops=ops)["psi0"]

    train_g = list(np.clip(float(g0) + rng.normal(0.0, init_radius, int(n_init)), -3.0, 2.0))
    X_train = [psi_at(gv) for gv in train_g]
    ae = MLPAutoencoderNP(dim, hidden=int(hidden), dz=int(dz), seed=int(seed))
    ae.train(np.stack(X_train), loss_type="fidelity", epochs=int(ae_epochs))
    mu, _ = ae.encode(np.stack(X_train))
    mu = np.mean(mu, axis=0)

    g = float(g0)
    g_traj: list[float] = []
    loss_traj: list[float] = []
    grad_traj: list[float] = []
    boot_steps: list[int] = []
    adam_m = adam_v = 0.0
    adam_t = 0
    stall = 0
    g_lo, g_hi = -2.4, -0.05
    for step in range(int(n_steps)):
        st = tfim_epstein_state(int(L), g, ops=ops)
        psi = st["psi0"]
        loss, grad_psi = ae.centroid_loss_and_grad_x(psi, mu)
        dLdg = float(np.dot(np.asarray(grad_psi, dtype=np.float64), st["dpsi_dg"]))
        if g_traj:
            t_arr = np.asarray(g_traj[-80:], dtype=np.float64)[:, None]
            rep_v, rep_g = trail_repulsion_and_grad(np.array([g]), t_arr, float(trail_w), float(trail_s))
            loss = float(loss) + float(rep_v)
            dLdg += float(rep_g[0])
        if g < g_lo + 0.12:
            dLdg -= 3.0 * (g_lo + 0.12 - g)
        elif g > g_hi - 0.12:
            dLdg += 3.0 * (g - (g_hi - 0.12))
        g_traj.append(g)
        loss_traj.append(float(loss))
        grad_traj.append(dLdg)
        adam_t += 1
        adam_m = 0.9 * adam_m + 0.1 * dLdg
        adam_v = 0.999 * adam_v + 0.001 * dLdg * dLdg
        mhat = adam_m / (1.0 - 0.9**adam_t)
        vhat = adam_v / (1.0 - 0.999**adam_t)
        dg = float(eta) * mhat / (np.sqrt(vhat) + 1e-8)
        g_new = float(np.clip(g - dg, g_lo, g_hi))
        window_stalled = (
            len(g_traj) >= int(stall_window)
            and abs(g_new - g_traj[-int(stall_window)]) < 1e-3
        )
        stall = stall + 1 if (abs(dLdg) < 1e-6 or window_stalled) else 0
        g = g_new
        if stall >= int(stall_window) and step + 1 < int(n_steps):
            boot_steps.append(int(step))
            cand = np.clip(g + rng.normal(0.0, boot_radius, int(boot_samples)), -3.0, 2.0)
            for gv in cand:
                train_g.append(float(gv))
                X_train.append(psi_at(float(gv)))
            ae.train(np.stack(X_train), loss_type="fidelity", epochs=int(boot_epochs))
            Z, _ = ae.encode(np.stack(X_train))
            mu = np.mean(Z, axis=0)
            adam_m = adam_v = 0.0
            adam_t = 0
            stall = 0
    return {
        "g_traj": np.asarray(g_traj, dtype=np.float64),
        "loss_traj": np.asarray(loss_traj, dtype=np.float64),
        "grad_traj": np.asarray(grad_traj, dtype=np.float64),
        "boot_steps": np.asarray(boot_steps, dtype=int),
        "g_final": float(g),
        "ae": ae,
        "mu": mu,
        "train_g": np.asarray(train_g, dtype=np.float64),
    }


def run_autonomous_qwz2d(m0: float = 2.25, alpha0: float = 0.85, N: int = 16,
                         H: int = 2, n_steps: int = 360, n_init: int = 20,
                         boot_samples: int = 16, hidden: int = 32, dz: int = 16,
                         ae_epochs: int = 250, boot_epochs: int = 120,
                         eta: float = 0.09, seed: int = 0, trail_w: float = 0.65,
                         trail_s: float = 0.45, stall_window: int = 18,
                         **kwargs):
    """Differentiable autonomous QWZ walk in the ``(m, alpha)`` plane.

    Starts from one trivial point, differentiates
    ``qwz_dhat_forward`` -> autoencoder centroid loss (plus trail
    repulsion in ``(m, alpha)``), projects the VJP via
    ``grad_m = g_theta[-1]``, ``grad_alpha = g_theta[1] + g_theta[H+1]``,
    and bootstraps on stall.  Chern sectors are read off exactly
    (``chern_exact_chebyshev``) at every visited point.
    """
    H = int(H)
    tables = make_qwz_tables(int(N), H)
    rng = np.random.default_rng(int(seed))
    m_lo, m_hi, a_lo, a_hi = -2.6, 2.6, 0.05, 1.35

    def clip_pt(pt):
        return np.array(
            [float(np.clip(pt[0], m_lo, m_hi)), float(np.clip(pt[1], a_lo, a_hi))],
            dtype=np.float64,
        )

    def feat(pt):
        th = qwz_slice_theta(float(pt[0]), float(pt[1]), H=H)
        dhat, _ = qwz_dhat_forward(th, tables)
        return dhat.ravel()

    pt0 = clip_pt([m0, alpha0])
    train_pts = [pt0.copy()]
    for _ in range(max(0, int(n_init) - 1)):
        train_pts.append(
            clip_pt(pt0 + rng.normal(0.0, [0.18, 0.12]))
        )
    X_train = [feat(pt) for pt in train_pts]
    ae = MLPAutoencoderNP(int(N) * int(N) * 3, hidden=int(hidden), dz=int(dz), seed=int(seed))
    ae.train(np.stack(X_train), loss_type="fidelity", epochs=int(ae_epochs))
    Z, _ = ae.encode(np.stack(X_train))
    mu = np.mean(Z, axis=0)

    pt = pt0.copy()
    trail: list[np.ndarray] = []
    coords: list[np.ndarray] = []
    loss_traj: list[float] = []
    grad_traj: list[np.ndarray] = []
    chern_traj: list[int] = []
    boot_steps: list[int] = []
    adam_m = np.zeros(2)
    adam_v = np.zeros(2)
    adam_t = 0
    steps_since_boot = 0
    for step in range(int(n_steps)):
        th = qwz_slice_theta(float(pt[0]), float(pt[1]), H=H)
        dhat, cache = qwz_dhat_forward(th, tables)
        loss_c, grad_x = ae.centroid_loss_and_grad_x(dhat.ravel(), mu)
        g_theta = qwz_dhat_vjp(np.asarray(grad_x).reshape(int(N), int(N), 3), cache, tables)
        grad_pt = np.array([g_theta[-1], g_theta[1] + g_theta[H + 1]], dtype=np.float64)
        trail_arr = np.stack(trail) if trail else np.empty((0, 2))
        rep_val, rep_grad = trail_repulsion_and_grad(pt, trail_arr, float(trail_w), float(trail_s))
        grad_pt = grad_pt + np.asarray(rep_grad, dtype=np.float64)
        # Soft wall barrier inside box so the walk reflects into the phase diagram.
        for idx, (lo, hi) in enumerate(((m_lo, m_hi), (a_lo, a_hi))):
            if pt[idx] < lo + 0.12:
                grad_pt[idx] -= 2.0 * (lo + 0.12 - pt[idx])
            elif pt[idx] > hi - 0.12:
                grad_pt[idx] += 2.0 * (pt[idx] - (hi - 0.12))
        coords.append(pt.copy())
        loss_traj.append(float(loss_c + rep_val))
        grad_traj.append(grad_pt.copy())
        chern_traj.append(int(chern_exact_chebyshev(th, H)[0]))
        trail.append(pt.copy())
        if len(trail) > 200:
            trail = trail[-200:]
        adam_t += 1
        adam_m = 0.9 * adam_m + 0.1 * grad_pt
        adam_v = 0.999 * adam_v + 0.001 * grad_pt * grad_pt
        mhat = adam_m / (1.0 - 0.9**adam_t)
        vhat = adam_v / (1.0 - 0.999**adam_t)
        pt_new = clip_pt(pt - float(eta) * mhat / (np.sqrt(vhat) + 1e-8))
        steps_since_boot += 1
        stalled = (
            steps_since_boot >= int(stall_window)
            and (
                float(np.linalg.norm(pt_new - coords[-int(stall_window)])) < 0.25
                or steps_since_boot >= 45
            )
        )
        pt = pt_new
        if stalled and step + 1 < int(n_steps):
            boot_steps.append(int(step))
            for _ in range(int(boot_samples)):
                cand = clip_pt(pt + rng.normal(0.0, [0.25, 0.15]))
                train_pts.append(cand)
                X_train.append(feat(cand))
            ae.train(np.stack(X_train), loss_type="fidelity", epochs=int(boot_epochs))
            Z, _ = ae.encode(np.stack(X_train))
            mu = np.mean(Z, axis=0)
            adam_m = np.zeros(2)
            adam_v = np.zeros(2)
            adam_t = 0
            steps_since_boot = 0
    coords_arr = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    sectors = np.unique(np.asarray(chern_traj, dtype=int)) if chern_traj else np.empty(0, dtype=int)
    return {
        "coords_traj": coords_arr,
        "trajectory": coords_arr,
        "pt_traj": coords_arr,
        "m_traj": coords_arr[:, 0] if len(coords_arr) else np.empty(0),
        "alpha_traj": coords_arr[:, 1] if len(coords_arr) else np.empty(0),
        "loss_traj": np.asarray(loss_traj, dtype=np.float64),
        "grad_traj": np.asarray(grad_traj, dtype=np.float64).reshape(-1, 2),
        "chern_traj": np.asarray(chern_traj, dtype=int),
        "boot_steps": np.asarray(boot_steps, dtype=int),
        "sectors_found": sectors,
        "n_sectors_found": int(len(sectors)),
        "ae": ae,
        "mu": mu,
    }

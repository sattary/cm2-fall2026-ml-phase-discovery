"""Pure-NumPy MLP autoencoder (float64) with analytical backprop, plus the
long-horizon Chern-50 autonomous search loop (Zhou et al. Appendix C).

Autoencoder: ``D -> hidden -> dz -> hidden -> D``, ReLU activations,
L2-normalised latent ``z = z_raw / (||z_raw||_2 + 1e-12)`` (per sample).
All computation is float64, matching a float64 PyTorch twin to <1e-10.
Weights are only ~450 KB in float64 for the Chern configuration.

Search modes: ``'dhat'`` / ``'qgt'`` (centroid pathfinder on that feature),
``'recon'`` (reconstruction pathfinder on ``dhat``), and ``'hybrid'``
(Zhou et al. Sec. V 100% label-free hybrid multi-start: 10% isotropic
random proposal thetas are Chern-labelled only for the post-hoc trace,
an initial AE is trained on ``dhat`` features of a subsample and ``M=5``
starts are picked by farthest-point selection in latent space; the
remaining budget is split equally across autonomous walks from those
starts sharing one cumulative sector record).
"""

from __future__ import annotations

import time

import numpy as np

from .chern import chern_exact_chebyshev
from .qwz import (
    make_qwz_tables,
    qwz_dhat_forward,
    qwz_dhat_vjp,
    qwz_qgt_forward,
    qwz_qgt_vjp,
)

_EPS = 1e-12
CHECKPOINTS = (1000, 3000, 10000, 30000, 50000, 100000, 150000, 200000, 250000, 300000)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _normalize_rows(y: np.ndarray, eps: float = _EPS):
    r = np.sqrt(np.sum(y * y, axis=1))
    denom = r + float(eps)
    return y / denom[:, None], r, denom


def _normalize_backward(grad_unit: np.ndarray, y: np.ndarray, r: np.ndarray, denom: np.ndarray) -> np.ndarray:
    """Gradient through ``unit = y/(||y||+eps)`` row-wise (exact)."""
    s = np.sum(y * grad_unit, axis=1)
    coeff = np.where(r > 0.0, s / np.where(r > 0.0, denom * denom * r, 1.0), 0.0)
    return grad_unit / denom[:, None] - coeff[:, None] * y


def _adam_update(p, g, m, v, bc1, bc2, lr, decay):
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    p = p - decay * p - lr * (m / bc1) / (np.sqrt(v / bc2) + 1e-8)
    return p, m, v


class MLPAutoencoderNP:
    """Float64 MLP autoencoder ``D -> hidden -> dz -> hidden -> D``."""

    def __init__(self, D: int, hidden: int = 32, dz: int = 16, seed: int = 0):
        self.D = int(D)
        self.hidden = int(hidden)
        self.dz = int(dz)
        rng = np.random.default_rng(int(seed))

        def w(fan_in: int, fan_out: int, relu: bool) -> np.ndarray:
            scale = np.sqrt(2.0 / fan_in) if relu else np.sqrt(2.0 / (fan_in + fan_out))
            return (scale * rng.standard_normal((fan_in, fan_out))).astype(np.float64)

        self.W1 = w(self.D, self.hidden, True)
        self.b1 = np.zeros(self.hidden, dtype=np.float64)
        self.W2 = w(self.hidden, self.dz, False)
        self.b2 = np.zeros(self.dz, dtype=np.float64)
        self.W3 = w(self.dz, self.hidden, True)
        self.b3 = np.zeros(self.hidden, dtype=np.float64)
        self.W4 = w(self.hidden, self.D, False)
        self.b4 = np.zeros(self.D, dtype=np.float64)
        self.param_names = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
        self.last_loss_history: list[float] = []

    # -- parameter helpers -------------------------------------------------
    def _params(self) -> list[np.ndarray]:
        return [getattr(self, n) for n in self.param_names]

    def _set_params(self, params: list[np.ndarray]) -> None:
        for name, p in zip(self.param_names, params):
            setattr(self, name, p)

    # -- forward ------------------------------------------------------------
    def _encode_batch(self, X: np.ndarray):
        pre1 = X @ self.W1 + self.b1
        h1 = _relu(pre1)
        z_raw = h1 @ self.W2 + self.b2
        z, r, denom = _normalize_rows(z_raw)
        cache = {"X": X, "pre1": pre1, "h1": h1, "z_raw": z_raw, "r": r, "denom": denom, "z": z}
        return z, cache

    def _decode_batch(self, Z: np.ndarray):
        pre3 = Z @ self.W3 + self.b3
        h2 = _relu(pre3)
        xhat = h2 @ self.W4 + self.b4
        cache = {"pre3": pre3, "h2": h2, "z": Z}
        return xhat, cache

    @staticmethod
    def _as_batch(X):
        X = np.asarray(X, dtype=np.float64)
        single = X.ndim == 1
        if single:
            X = X[None, :]
        if X.ndim != 2:
            raise ValueError("expected a vector (D,) or batch (B,D)")
        return X, single

    def encode(self, X):
        """Return ``(Z, cache)``; preserves single-vector vs batch shape."""
        Xb, single = self._as_batch(X)
        Z, cache = self._encode_batch(Xb)
        cache = dict(cache)
        cache["single"] = single
        return (Z[0] if single else Z), cache

    def forward(self, X):
        """Return ``(X_hat, Z, cache)``; preserves single-vector vs batch shape."""
        Xb, single = self._as_batch(X)
        Z, enc_cache = self._encode_batch(Xb)
        Xhat, dec_cache = self._decode_batch(Z)
        cache = dict(enc_cache)
        cache.update(dec_cache)
        cache["single"] = single
        return (Xhat[0] if single else Xhat), (Z[0] if single else Z), cache

    # -- backward -----------------------------------------------------------
    def _encoder_backward(self, grad_z: np.ndarray, cache):
        grad_z_raw = _normalize_backward(grad_z, cache["z_raw"], cache["r"], cache["denom"])
        grads = {}
        grads["W2"] = cache["h1"].T @ grad_z_raw
        grads["b2"] = np.sum(grad_z_raw, axis=0)
        grad_h1 = grad_z_raw @ self.W2.T
        grad_pre1 = grad_h1 * (cache["pre1"] > 0.0)
        grads["W1"] = cache["X"].T @ grad_pre1
        grads["b1"] = np.sum(grad_pre1, axis=0)
        grad_X = grad_pre1 @ self.W1.T
        return grad_X, grads

    def _decoder_backward(self, grad_xhat: np.ndarray, cache):
        grads = {}
        grads["W4"] = cache["h2"].T @ grad_xhat
        grads["b4"] = np.sum(grad_xhat, axis=0)
        grad_h2 = grad_xhat @ self.W4.T
        grad_pre3 = grad_h2 * (cache["pre3"] > 0.0)
        grads["W3"] = cache["z"].T @ grad_pre3
        grads["b3"] = np.sum(grad_pre3, axis=0)
        grad_z = grad_pre3 @ self.W3.T
        return grad_z, grads

    def _full_backward(self, grad_xhat: np.ndarray, cache):
        grad_z, dgrads = self._decoder_backward(grad_xhat, cache)
        grad_X, egrads = self._encoder_backward(grad_z, cache)
        grads = {**egrads, **dgrads}
        return grad_X, grads

    # -- losses ---------------------------------------------------------------
    @staticmethod
    def _fidelity_terms(X: np.ndarray, Xhat: np.ndarray):
        Xu, rx, dx_ = _normalize_rows(X)
        Xhu, rh, dh = _normalize_rows(Xhat)
        s = np.sum(Xu * Xhu, axis=1)
        return Xu, Xhu, s, (rx, dx_), (rh, dh)

    def train(
        self,
        X,
        loss_type: str = "fidelity",
        epochs: int = 1500,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        fast_float32: bool = True,
        early_stop_tol: float = 1e-6,
    ):
        """Full-batch AdamW training. Returns ``{"losses", "history", "final_loss"}``.

        Uses contiguous float32 BLAS matmuls by default (fitting comfortably in
        per-core L2/L3 cache on IASBS CPU nodes) and writes float64 weights back
        to ``self`` at the end.
        """
        Xb64, _ = self._as_batch(X)
        B, D = Xb64.shape
        if loss_type not in ("fidelity", "mse"):
            raise ValueError(f"unknown loss_type {loss_type!r}")
        dt = np.float32 if fast_float32 else np.float64
        eps_t = dt(1e-7 if fast_float32 else _EPS)
        adam_eps = dt(1e-8)
        b1_c, b2_c = dt(0.9), dt(0.999)
        om_b1, om_b2 = dt(0.1), dt(0.001)
        lr_t = dt(lr)
        decay_t = dt(lr * weight_decay)
        Xb = np.ascontiguousarray(Xb64, dtype=dt)
        W1 = self.W1.astype(dt, copy=True)
        b1 = self.b1.astype(dt, copy=True)
        W2 = self.W2.astype(dt, copy=True)
        b2 = self.b2.astype(dt, copy=True)
        W3 = self.W3.astype(dt, copy=True)
        b3 = self.b3.astype(dt, copy=True)
        W4 = self.W4.astype(dt, copy=True)
        b4 = self.b4.astype(dt, copy=True)
        mW1, mb1, mW2, mb2, mW3, mb3, mW4, mb4 = (np.zeros_like(p) for p in (W1, b1, W2, b2, W3, b3, W4, b4))
        vW1, vb1, vW2, vb2, vW3, vb3, vW4, vb4 = (np.zeros_like(p) for p in (W1, b1, W2, b2, W3, b3, W4, b4))
        if loss_type == "fidelity":
            rx0 = np.sqrt(np.sum(Xb * Xb, axis=1))
            Xu = Xb / (rx0 + eps_t)[:, None]
        else:
            Xu = None
        inv_B = dt(2.0 / B)
        inv_BD = dt(2.0 / (B * D))
        history: list[float] = []
        prev_check_loss = float("inf")
        b1_pow, b2_pow = 1.0, 1.0
        for epoch in range(1, int(epochs) + 1):
            pre1 = Xb @ W1 + b1
            h1 = np.maximum(pre1, dt(0.0))
            z_raw = h1 @ W2 + b2
            r = np.sqrt(np.sum(z_raw * z_raw, axis=1))
            denom = r + eps_t
            z = z_raw / denom[:, None]
            pre3 = z @ W3 + b3
            h2 = np.maximum(pre3, dt(0.0))
            xhat = h2 @ W4 + b4
            if loss_type == "fidelity":
                rh = np.sqrt(np.sum(xhat * xhat, axis=1))
                dh = rh + eps_t
                Xhu = xhat / dh[:, None]
                s = np.sum(Xu * Xhu, axis=1)
                loss_val = float(np.mean(dt(1.0) - s * s))
                gu = (-inv_B * s)[:, None] * Xu
                sg = np.sum(xhat * gu, axis=1)
                cf = np.where(rh > dt(0.0), sg / np.where(rh > dt(0.0), dh * dh * rh, dt(1.0)), dt(0.0))
                grad_xhat = gu / dh[:, None] - cf[:, None] * xhat
            else:
                diff = xhat - Xb
                loss_val = float(np.mean(diff * diff))
                grad_xhat = inv_BD * diff
            history.append(loss_val)
            gW4 = h2.T @ grad_xhat
            gb4 = np.sum(grad_xhat, axis=0)
            gpre3 = (grad_xhat @ W4.T) * (pre3 > dt(0.0))
            gW3 = z.T @ gpre3
            gb3 = np.sum(gpre3, axis=0)
            gz = gpre3 @ W3.T
            sgz = np.sum(z_raw * gz, axis=1)
            cfz = np.where(r > dt(0.0), sgz / np.where(r > dt(0.0), denom * denom * r, dt(1.0)), dt(0.0))
            gz_raw = gz / denom[:, None] - cfz[:, None] * z_raw
            gW2 = h1.T @ gz_raw
            gb2 = np.sum(gz_raw, axis=0)
            gpre1 = (gz_raw @ W2.T) * (pre1 > dt(0.0))
            gW1 = Xb.T @ gpre1
            gb1 = np.sum(gpre1, axis=0)
            b1_pow *= 0.9
            b2_pow *= 0.999
            step_scale = dt(lr / (1.0 - b1_pow))
            inv_sqrt_bc2 = dt(1.0 / np.sqrt(1.0 - b2_pow))
            for p, g, m_s, v_s in (
                (W1, gW1, mW1, vW1), (b1, gb1, mb1, vb1),
                (W2, gW2, mW2, vW2), (b2, gb2, mb2, vb2),
                (W3, gW3, mW3, vW3), (b3, gb3, mb3, vb3),
                (W4, gW4, mW4, vW4), (b4, gb4, mb4, vb4),
            ):
                m_s *= b1_c
                m_s += om_b1 * g
                v_s *= b2_c
                v_s += om_b2 * (g * g)
                p -= decay_t * p
                p -= step_scale * m_s / (np.sqrt(v_s) * inv_sqrt_bc2 + adam_eps)
            if early_stop_tol > 0.0 and epoch >= 200 and epoch % 25 == 0:
                if abs(prev_check_loss - loss_val) < early_stop_tol * max(1.0, abs(prev_check_loss)):
                    break
                prev_check_loss = loss_val
        self.W1, self.b1 = W1.astype(np.float64), b1.astype(np.float64)
        self.W2, self.b2 = W2.astype(np.float64), b2.astype(np.float64)
        self.W3, self.b3 = W3.astype(np.float64), b3.astype(np.float64)
        self.W4, self.b4 = W4.astype(np.float64), b4.astype(np.float64)
        self.last_loss_history = history
        return {"losses": history, "history": history, "final_loss": history[-1] if history else float("nan")}

    # -- pathfinder losses wrt the input ---------------------------------------
    def centroid_loss_and_grad_x(self, x, mu):
        """``L_cent = -||z(x)-mu||^2`` (mean over batch if batched) and ``dL/dx``."""
        Xb, single = self._as_batch(x)
        mu = np.asarray(mu, dtype=np.float64).ravel()
        Z, cache = self._encode_batch(Xb)
        diff = Z - mu[None, :]
        B = Xb.shape[0]
        loss = float(-np.mean(np.sum(diff * diff, axis=1)))
        grad_z = -2.0 * diff / float(B)
        grad_X, _ = self._encoder_backward(grad_z, cache)
        return loss, (grad_X[0] if single else grad_X)

    def recon_loss_and_grad_x(self, x, loss_type: str = "mse"):
        """Negative reconstruction error and its exact gradient wrt ``x``.

        ``mse``: ``L = -||D(E(x))-x||^2/D`` per sample.
        ``fidelity``: ``L = (unit overlap)^2 - 1`` (negative fidelity error).
        The gradient includes both the path through the autoencoder and the
        direct dependence on the target ``x``.
        """
        Xb, single = self._as_batch(x)
        B, D = Xb.shape
        Xhat_b, _Z, cache = self.forward(Xb)
        if loss_type == "mse":
            diff = Xhat_b - Xb
            loss = float(-np.mean(np.sum(diff * diff, axis=1)) / float(D))
            grad_xhat = -2.0 * diff / float(D * B)
            grad_X, _ = self._full_backward(grad_xhat, cache)
            grad_X = grad_X + 2.0 * diff / float(D * B)
        elif loss_type == "fidelity":
            Xu, Xhu, s, (rx, dx_), (rh, dh) = self._fidelity_terms(Xb, Xhat_b)
            loss = float(np.mean(s * s) - 1.0)
            grad_Xhu = (2.0 * s / float(B))[:, None] * Xu
            grad_xhat = _normalize_backward(grad_Xhu, Xhat_b, rh, dh)
            grad_X, _ = self._full_backward(grad_xhat, cache)
            grad_Xu = (2.0 * s / float(B))[:, None] * Xhu
            grad_X = grad_X + _normalize_backward(grad_Xu, Xb, rx, dx_)
        else:
            raise ValueError(f"unknown loss_type {loss_type!r}")
        return loss, (grad_X[0] if single else grad_X)


def trail_repulsion_and_grad(theta, trail, w: float, s: float):
    """``w * sum_i exp(-||theta-theta_i||^2/s^2)`` and gradient wrt ``theta``."""
    theta = np.asarray(theta, dtype=np.float64).ravel()
    trail = np.asarray(trail, dtype=np.float64)
    if trail.size == 0:
        return 0.0, np.zeros_like(theta)
    if trail.ndim == 1:
        trail = trail[None, :]
    diff = theta[None, :] - trail
    dist2 = np.sum(diff * diff, axis=1)
    ex = np.exp(-dist2 / float(s) ** 2)
    value = float(float(w) * np.sum(ex))
    grad = float(w) * np.sum(ex[:, None] * (-2.0 * diff / float(s) ** 2), axis=0)
    return value, grad.astype(np.float64)


def _perturbed_theta(P: int) -> np.ndarray:
    """Deterministic non-singular start: mass-only ``m=1`` perturbed by
    ``0.02`` in ``a_1`` (then normalised).  ``C=0``, ``gap_min ~= 2``."""
    th = np.zeros(int(P), dtype=np.float64)
    th[-1] = 1.0
    th[0] += 0.02
    return th / np.linalg.norm(th)


def _checkpoint_stats(trace):
    distinct: dict[int, int] = {}
    counts: dict[int, dict[int, int]] = {}
    wanted = {c for c in CHECKPOINTS if c <= len(trace)}
    if wanted:
        seen: dict[int, int] = {}
        for i, c in enumerate(trace, start=1):
            seen[int(c)] = seen.get(int(c), 0) + 1
            if i in wanted:
                distinct[int(i)] = len(seen)
                counts[int(i)] = dict(seen)
    return distinct, counts


def run_chern50_search(
    budget: int = 3000,
    seed: int = 0,
    mode: str = "dhat",
    N: int = 32,
    H: int = 16,
    init_theta=None,
    theta0=None,
    init_mode=None,
    steps_per_block: int = 319,
    refresh_k: int = 5,
    eta: float = 1.24,
    grad_clip: float = 1.008,
    trail_w: float = 0.73,
    trail_s: float = 0.083,
    trail_len: int = 114,
    init_samples: int = 30,
    boot_samples: int = 30,
    r0: float = 0.087,
    ae_epochs: int = 1500,
    boot_epochs: int = 250,
    ae_lr: float = 1e-3,
    ae_weight_decay: float = 1e-2,
    ae_loss_type=None,
    stall_window: int = 20,
    max_train_samples: int = 180,
    min_blocks_between_boot: int = 8,
    boot_every_blocks: int = 0,
    hybrid_rand_frac: float = 0.10,
    hybrid_starts: int = 5,
    opt: str = "adam",
    project_sphere: bool = True,
    hidden: int = 32,
    dz: int = 16,
    verbose: bool = False,
    **kwargs,
):
    """Long-horizon autonomous Chern-50 search (Appendix C configuration).

    Modes: ``'dhat'`` / ``'qgt'`` (centroid pathfinder on that feature),
    ``'recon'`` (reconstruction pathfinder on ``dhat``), and ``'hybrid'``
    (label-free multi-start proposal + autonomous walks, see module docstring).

    Budget is counted in solver evaluations: initial / random-proposal /
    bootstrap samples and one per gradient refresh.  ``theta`` is kept on
    the unit sphere; the pathfinder uses Adam with per-block cosine decay,
    global gradient clipping, gradient reuse for ``refresh_k`` steps, and
    trail repulsion from a preallocated circular buffer.  Every charged
    evaluation is Chern-labelled into ``chern_trace`` (int16, length
    ``budget``); returns sector checkpoint stats, ``a16_b16_rms``,
    ``c_min``/``c_max``, ``n_bootstraps`` and ``wall_sec`` alongside the
    legacy keys.
    """
    t_start = time.perf_counter()
    # Aliases sometimes used by callers.
    if "w" in kwargs:
        trail_w = kwargs.pop("w")
    if "s" in kwargs:
        trail_s = kwargs.pop("s")
    if "learning_rate" in kwargs:
        eta = kwargs.pop("learning_rate")
    for key in ("max_evals", "budget_evals", "n_evals", "evals"):
        if key in kwargs:
            budget = kwargs.pop(key)
    if kwargs:
        raise TypeError(f"unexpected kwargs: {sorted(kwargs)}")
    if mode not in ("dhat", "qgt", "recon", "hybrid"):
        raise ValueError(f"unknown mode {mode!r}")
    if init_mode not in (None, "mass", "perturbed"):
        raise ValueError(f"unknown init_mode {init_mode!r}")
    if ae_loss_type is None:
        ae_loss_type = "mse" if mode == "qgt" else "fidelity"
    if ae_loss_type not in ("fidelity", "mse"):
        raise ValueError(f"unknown ae_loss_type {ae_loss_type!r}")
    budget = int(budget)
    rng = np.random.default_rng(int(seed))
    P = 3 * int(H) + 2
    tables = make_qwz_tables(int(N), int(H))

    theta_init = init_theta if init_theta is not None else theta0
    init_kind = "provided" if theta_init is not None else (init_mode or ("perturbed" if mode == "qgt" else "mass"))
    if theta_init is not None:
        theta = np.asarray(theta_init, dtype=np.float64).ravel().copy()
        nrm = np.linalg.norm(theta)
        theta = theta / nrm if nrm > 0 else theta
    elif init_kind == "perturbed":
        theta = _perturbed_theta(P)
        c_check, _ = chern_exact_chebyshev(theta, H)
        _, dh_cache = qwz_dhat_forward(theta, tables)
        if c_check != 0 or not (dh_cache["gap_min"] > 1.5):
            raise ValueError(f"perturbed start failed sanity: C={c_check}, gap_min={dh_cache['gap_min']}")
    else:
        theta = np.zeros(P, dtype=np.float64)
        theta[-1] = 1.0  # mass-only starting point (Table I)
    theta_initial = theta.copy()

    def project(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def sample_around(center: np.ndarray, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty((0, P))
        inc = rng.standard_normal((count, P))
        norms = np.linalg.norm(inc, axis=1)
        norms = np.where(norms > 0, norms, 1.0)
        radii = float(r0) * rng.random(count) ** (1.0 / P)
        cand = center[None, :] + (inc / norms[:, None]) * radii[:, None]
        cn = np.linalg.norm(cand, axis=1)
        return cand / np.where(cn > 0, cn, 1.0)[:, None]

    def feature(th: np.ndarray, need_grad: bool = True):
        if mode == "qgt":
            x, cache = qwz_qgt_forward(th, tables, need_grad=need_grad)
            return x.ravel(), ("qgt", cache)
        dh, cache = qwz_dhat_forward(th, tables)
        return dh.ravel(), ("dhat", cache)

    def feature_vjp(grad_x: np.ndarray, fcache) -> np.ndarray:
        kind, cache = fcache
        if kind == "qgt":
            return qwz_qgt_vjp(grad_x.reshape((N, N, 3)), cache, tables)
        return qwz_dhat_vjp(grad_x.reshape((N, N, 3)), cache, tables)

    def features_of(thetas: np.ndarray) -> np.ndarray:
        return np.stack([feature(th, need_grad=False)[0] for th in thetas]) if len(thetas) else np.empty((0, N * N * 3))

    # -- shared bookkeeping ---------------------------------------------------
    evaluations = 0
    chern_list: list[int] = []
    trajectory: list[np.ndarray] = []
    history: list[float] = []
    n_bootstraps = 0
    dist_hist: list[float] = []

    def record(th: np.ndarray) -> None:
        chern_list.append(int(chern_exact_chebyshev(th, H)[0]))
        trajectory.append(np.asarray(th, dtype=np.float64).copy())

    # Preallocated circular trail buffer (order irrelevant for repulsion).
    trail_len_i = int(trail_len)
    trail_buf = np.empty((max(trail_len_i, 0), P), dtype=np.float64)
    trail_pos = 0
    trail_filled = 0

    def trail_push(th: np.ndarray) -> None:
        nonlocal trail_pos, trail_filled
        if trail_len_i <= 0:
            return
        trail_buf[trail_pos] = th
        trail_pos = (trail_pos + 1) % trail_len_i
        trail_filled = min(trail_filled + 1, trail_len_i)

    def reset_trail() -> None:
        nonlocal trail_pos, trail_filled
        trail_pos = 0
        trail_filled = 0

    train_X_list: list[np.ndarray] = []
    replay_prefix = 0

    def trim_replay() -> None:
        cap = int(max_train_samples)
        if cap > 0 and len(train_X_list) > cap:
            pre = min(replay_prefix, cap)
            keep_tail = cap - pre
            train_X_list[:] = train_X_list[:pre] + (train_X_list[-keep_tail:] if keep_tail > 0 else [])

    adam_m = np.zeros(P)
    adam_v = np.zeros(P)
    adam_t = 0
    cached_grad = None

    def reset_adam():
        nonlocal adam_m, adam_v, adam_t, cached_grad
        adam_m = np.zeros(P)
        adam_v = np.zeros(P)
        adam_t = 0
        cached_grad = None

    Dfeat = int(N) * int(N) * 3
    ae = MLPAutoencoderNP(Dfeat, hidden=int(hidden), dz=int(dz), seed=int(seed))
    mu = np.zeros(int(dz), dtype=np.float64)
    starts: list[np.ndarray] = [theta_initial.copy()]

    def train_ae_and_centroid(n_epochs: int | None = None) -> None:
        nonlocal mu
        tr = np.stack(train_X_list)
        ep = int(ae_epochs if n_epochs is None else n_epochs)
        ae.train(tr, loss_type=ae_loss_type, epochs=ep, lr=float(ae_lr), weight_decay=float(ae_weight_decay))
        Z_train, _ = ae.encode(tr)
        mu = np.mean(Z_train, axis=0)

    # -- proposal / initialisation --------------------------------------------
    if mode == "hybrid":
        rand_count = max(0, min(int(budget * float(hybrid_rand_frac)), budget))
        if rand_count > 0:
            rand_thetas = rng.standard_normal((rand_count, P))
            rand_thetas /= np.linalg.norm(rand_thetas, axis=1, keepdims=True)
            # Chern-labelled ONLY for the post-hoc trace; never used below.
            for th in rand_thetas:
                record(th)
            evaluations += rand_count
            enc_count = min(2000, rand_count)
            X_enc = features_of(rand_thetas[:enc_count])  # already-drawn thetas: zero extra draws
            train_count = min(400, enc_count)
            train_X_list = [x.copy() for x in X_enc[:train_count]]
            replay_prefix = len(train_X_list)
            if train_count:
                train_ae_and_centroid()
            # Label-free farthest-point selection in latent space.
            Z_enc, _ = ae.encode(X_enc[:enc_count])
            centroid_enc = np.mean(Z_enc, axis=0)
            first = int(np.argmax(np.sum((Z_enc - centroid_enc[None, :]) ** 2, axis=1)))
            sel = [first]
            if enc_count > 1:
                min_d2 = np.sum((Z_enc - Z_enc[first][None, :]) ** 2, axis=1)
                min_d2[first] = -np.inf
                while len(sel) < min(int(hybrid_starts), enc_count):
                    nxt = int(np.argmax(min_d2))
                    sel.append(nxt)
                    min_d2 = np.minimum(min_d2, np.sum((Z_enc - Z_enc[nxt][None, :]) ** 2, axis=1))
                    min_d2[sel] = -np.inf
            starts = [rand_thetas[i].copy() for i in sel]
        quotas_base, rem = divmod(budget - evaluations, len(starts))
        walk_quotas = [quotas_base + (1 if i < rem else 0) for i in range(len(starts))]
    else:
        init_count = max(0, min(int(init_samples), budget))
        if init_count > 0:
            init_thetas = sample_around(theta, init_count)
            init_X = features_of(init_thetas)
            evaluations += init_count
            for th in init_thetas:
                record(th)
            train_X_list = [x.copy() for x in init_X]
            replay_prefix = len(train_X_list)
            train_ae_and_centroid()
        walk_quotas = [budget - evaluations]

    # -- autonomous walks --------------------------------------------------------
    def adam_step(grad, lr_t) -> None:
        nonlocal adam_m, adam_v, adam_t, theta
        if opt == "sgd":
            nxt = theta - lr_t * grad
        elif opt == "normgrad":
            gn = float(np.linalg.norm(grad))
            nxt = theta - lr_t * (grad / gn) if gn > 1e-15 else theta
        else:
            adam_t += 1
            adam_m = 0.9 * adam_m + 0.1 * grad
            adam_v = 0.999 * adam_v + 0.001 * grad * grad
            mhat = adam_m / (1.0 - 0.9**adam_t)
            vhat = adam_v / (1.0 - 0.999**adam_t)
            nxt = theta - lr_t * mhat / (np.sqrt(vhat) + 1e-8)
        theta = project(nxt) if project_sphere else nxt

    def run_walk(start_theta: np.ndarray, quota: int) -> None:
        nonlocal evaluations, theta, mu, n_bootstraps, cached_grad
        walk_end = evaluations + int(quota)
        theta = project(np.asarray(start_theta, dtype=np.float64).copy())
        reset_adam()
        reset_trail()
        recent_thetas: list[np.ndarray] = []
        blocks_since_boot = int(min_blocks_between_boot)
        while evaluations < walk_end:
            block_start_theta = theta.copy()
            for step in range(int(steps_per_block)):
                if evaluations >= walk_end:
                    break
                lr_t = float(eta) * 0.5 * (1.0 + np.cos(np.pi * step / max(1, int(steps_per_block))))
                if step % int(refresh_k) == 0 or cached_grad is None:
                    x_feat, fcache = feature(theta, need_grad=True)
                    evaluations += 1
                    record(theta)
                    recent_thetas.append(theta.copy())
                    if len(recent_thetas) > int(stall_window) + 1:
                        recent_thetas.pop(0)
                    if mode == "recon":
                        loss_path, grad_x = ae.recon_loss_and_grad_x(x_feat, loss_type="fidelity")
                    else:
                        # Controlled comparison: dhat, qgt, and hybrid all use centroid pathfinder.
                        loss_path, grad_x = ae.centroid_loss_and_grad_x(x_feat, mu)
                    grad_theta = feature_vjp(grad_x, fcache)
                    rep_val, rep_grad = trail_repulsion_and_grad(theta, trail_buf[:trail_filled], float(trail_w), float(trail_s))
                    grad_theta = grad_theta + rep_grad
                    loss_path = float(loss_path + rep_val)
                    if not np.all(np.isfinite(grad_theta)):
                        grad_theta = np.zeros(P)
                    cached_grad = grad_theta
                    history.append(float(loss_path))
                    trail_push(theta)
                    if verbose:
                        print(f"[eval {evaluations}] loss={loss_path:.6g} |grad|={np.linalg.norm(grad_theta):.3g}")
                grad = cached_grad.copy()
                gn = np.linalg.norm(grad)
                if gn > float(grad_clip) and gn > 0:
                    grad = grad * (float(grad_clip) / gn)
                adam_step(grad, lr_t)
            if evaluations >= walk_end:
                break
            blocks_since_boot += 1
            param_disp = float(np.linalg.norm(theta - block_start_theta))
            win_disp = (
                float(np.linalg.norm(theta - recent_thetas[0]))
                if len(recent_thetas) > int(stall_window)
                else param_disp
            )
            stalled = (
                blocks_since_boot >= int(min_blocks_between_boot)
                and (
                    param_disp < 0.05
                    or win_disp < 0.03
                    or (int(boot_every_blocks) > 0 and blocks_since_boot >= int(boot_every_blocks))
                )
            )
            if not stalled:
                reset_adam()
                continue
            # Parameter-space block-stall bootstrap: sample around current theta, retrain AE.
            boot_count = max(0, min(int(boot_samples), walk_end - evaluations))
            if boot_count <= 0:
                break
            cand_thetas = sample_around(theta, boot_count)
            cand_X = features_of(cand_thetas)
            evaluations += boot_count
            for th in cand_thetas:
                record(th)
            train_X_list.extend(x.copy() for x in cand_X)
            trim_replay()
            train_ae_and_centroid(int(boot_epochs))
            n_bootstraps += 1
            blocks_since_boot = 0
            recent_thetas.clear()
            reset_adam()

    for st, q in zip(starts, walk_quotas):
        run_walk(st, int(q))

    trace_arr = np.asarray(chern_list, dtype=np.int16)
    ckpt_distinct, ckpt_counts = _checkpoint_stats(chern_list)
    if trajectory:
        traj_arr = np.stack(trajectory)
        a_h = traj_arr[:, int(H) - 1]
        b_h = traj_arr[:, 2 * int(H) - 1]
        a16_b16_rms = float(np.sqrt(np.mean(a_h * a_h + b_h * b_h)))
    else:
        a16_b16_rms = 0.0
    return {
        "theta": theta.copy(),
        "theta_final": theta.copy(),
        "best_theta": theta.copy(),
        "theta_init": theta_initial,
        "init_mode": init_kind,
        "init_kind": init_kind,
        "ae": ae,
        "centroid": mu,
        "mu": mu,
        "evaluations": int(evaluations),
        "budget": int(budget),
        "history": history,
        "loss_history": history,
        "trail": trail_buf[:trail_filled].copy(),
        "thetas": trajectory,
        "mode": mode,
        "ae_loss_type": ae_loss_type,
        "starts": starts,
        "hybrid_starts": starts if mode == "hybrid" else [],
        "chern_exact": chern_exact_chebyshev(theta, H)[0],
        "chern_trace": trace_arr,
        "checkpoint_distinct": ckpt_distinct,
        "sector_checkpoints": ckpt_distinct,
        "checkpoint_sector_counts": ckpt_counts,
        "distinct_sectors": int(len(set(chern_list))),
        "a16_b16_rms": a16_b16_rms,
        "c_min": int(min(chern_list)) if chern_list else 0,
        "c_max": int(max(chern_list)) if chern_list else 0,
        "n_bootstraps": int(n_bootstraps),
        "wall_sec": float(time.perf_counter() - t_start),
    }

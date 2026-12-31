"""Generalised QWZ d-vector, d-hat and discrete QGT with exact VJPs.

Model (Eq. (12), harmonic cutoff ``H``, ``theta`` length ``3H+2``)::

    a = theta[0:H], b = theta[H:2H], c = theta[2H:3H], e = theta[3H], m = theta[3H+1]
    d_x = sum_n a_n sin(n k_x),  d_y = sum_n b_n sin(n k_y)
    d_z = m + sum_n c_n (cos(n k_x) + cos(n k_y)) + e cos(k_x) cos(k_y)

Arrays are indexed ``[k_x, k_y, component]``.  ``dhat = d / (||d|| + eps)``
with ``eps = 1e-12`` by default (the numpy VJP implements exactly this
normalisation, matching the PyTorch references below).

The 3-channel QGT input is

* ch0: ``d_FS_x^2 = 0.5 * (1 - dhat(k) . dhat(k+dx))``
* ch1: ``d_FS_y^2 = 0.5 * (1 - dhat(k) . dhat(k+dy))``
* ch2: ``F12 / pi``, ``F12`` the Berg-Luescher plaquette Berry flux of the
  occupied band, ``F12 = -(Omega_1 + Omega_2)/2`` for the CCW triangles
  ``(i,j)->(i+1,j)->(i+1,j+1)`` and ``(i,j)->(i+1,j+1)->(i,j+1)``.
  Hence ``sum(ch2)/2 = sum(F12)/(2*pi) = C`` (same convention as
  ``mlpd.chern.chern_fhs``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class QWZTables:
    """Precomputed trig tables on an ``N x N`` Brillouin-zone grid."""

    H: int
    N: int
    k: np.ndarray  # (N,)
    sin_nk: np.ndarray  # (H, N): sin(n k), n=1..H
    cos_nk: np.ndarray  # (H, N): cos(n k)
    cos_k: np.ndarray  # (N,)
    shift: float = 0.0


def make_qwz_tables(N: int, H: int = 16, shift: float = 0.0) -> QWZTables:
    """Build tables for ``k = 2*pi*(arange(N)+shift)/N``."""
    k = 2.0 * np.pi * (np.arange(N, dtype=np.float64) + float(shift)) / float(N)
    n = np.arange(1, H + 1, dtype=np.float64)
    angles = n[:, None] * k[None, :]
    return QWZTables(
        H=int(H),
        N=int(N),
        k=k,
        sin_nk=np.sin(angles),
        cos_nk=np.cos(angles),
        cos_k=np.cos(k),
        shift=float(shift),
    )


def qwz_unpack(theta, H: int | None = None):
    """Unpack ``theta`` into ``(a, b, c, e, m)``."""
    theta = np.asarray(theta, dtype=np.float64).ravel()
    n = theta.shape[0]
    if H is None:
        if (n - 2) % 3 != 0:
            raise ValueError(f"theta length {n} is not of the form 3H+2")
        H = (n - 2) // 3
    if n != 3 * int(H) + 2:
        raise ValueError(f"theta length {n} inconsistent with H={H}")
    H = int(H)
    return theta[0:H], theta[H : 2 * H], theta[2 * H : 3 * H], float(theta[3 * H]), float(theta[3 * H + 1])


def qwz_slice_theta(m: float, alpha: float, H: int = 2) -> np.ndarray:
    """Pack ``(m, alpha)`` for ``d_x = sin kx + alpha sin 2kx`` (likewise
    ``d_y``) and ``d_z = m + cos kx + cos ky`` into the ``3H+2`` layout."""
    theta = np.zeros(3 * int(H) + 2, dtype=np.float64)
    theta[0] = 1.0
    if H >= 2:
        theta[1] = float(alpha)
    theta[H] = 1.0
    if H >= 2:
        theta[H + 1] = float(alpha)
    theta[2 * H] = 1.0
    theta[3 * H + 1] = float(m)
    return theta


def qwz_d_vec(theta, tables: QWZTables):
    """Return ``(d, norm)`` with ``d`` of shape ``(N, N, 3)``."""
    a, b, c, e, m = qwz_unpack(theta, tables.H)
    dx_1d = a @ tables.sin_nk  # (N,) over k_x
    dy_1d = b @ tables.sin_nk  # (N,) over k_y
    dz_1d = c @ tables.cos_nk  # (N,)
    dz = (
        m
        + dz_1d[:, None]
        + dz_1d[None, :]
        + float(e) * tables.cos_k[:, None] * tables.cos_k[None, :]
    )
    N = tables.N
    d = np.empty((N, N, 3), dtype=np.float64)
    d[:, :, 0] = dx_1d[:, None]
    d[:, :, 1] = dy_1d[None, :]
    d[:, :, 2] = dz
    norm = np.sqrt(dx_1d[:, None] ** 2 + dy_1d[None, :] ** 2 + dz * dz)
    return d, norm


def qwz_dhat_forward(theta, tables: QWZTables, eps: float = 1e-12):
    """Return ``(dhat, cache)``; cache holds ``d, inv_norm, dhat, gap_min, norm``."""
    d, norm = qwz_d_vec(theta, tables)
    inv_norm = 1.0 / (norm + float(eps))
    dhat = d * inv_norm[:, :, None]
    cache = {
        "d": d,
        "inv_norm": inv_norm,
        "dhat": dhat,
        "norm": norm,
        "gap_min": 2.0 * float(np.min(norm)),
        "eps": float(eps),
    }
    return dhat, cache


def qwz_dhat_vjp(grad_dhat, cache, tables: QWZTables) -> np.ndarray:
    """Exact VJP of ``qwz_dhat_forward``: ``grad_dhat (N,N,3) -> grad_theta``."""
    grad_dhat = np.asarray(grad_dhat, dtype=np.float64)
    d = cache["d"]
    inv = cache["inv_norm"]
    norm = cache["norm"]
    # dhat_i = d_i / (||d||+eps):
    # grad_d_j = inv*grad_j - inv^2/||d|| * d_j * (d . grad)   (||d||>0)
    s = np.sum(d * grad_dhat, axis=-1)
    coeff = np.where(norm > 0.0, inv * inv / np.where(norm > 0.0, norm, 1.0), 0.0)
    grad_d = inv[:, :, None] * grad_dhat - coeff[:, :, None] * d * s[:, :, None]
    H = tables.H
    grad_a = tables.sin_nk @ np.sum(grad_d[:, :, 0], axis=1)
    grad_b = tables.sin_nk @ np.sum(grad_d[:, :, 1], axis=0)
    gdz = grad_d[:, :, 2]
    grad_c = tables.cos_nk @ np.sum(gdz, axis=1) + tables.cos_nk @ np.sum(gdz, axis=0)
    grad_e = float(tables.cos_k @ gdz @ tables.cos_k)
    grad_m = float(np.sum(gdz))
    return np.concatenate([grad_a, grad_b, grad_c, [grad_e, grad_m]]).astype(np.float64)


def _solid_angle_and_grads(u, v, w, need_grad: bool = True):
    """``Omega=2 atan2(A,B)`` and gradients wrt ``(u, v, w)`` (last axis).

    Inlined 3-component cross products (zero ``np.cross``).  With
    ``need_grad=False`` only ``omega`` is computed (grads are ``None``).
    """
    u0, u1, u2 = u[:, :, 0], u[:, :, 1], u[:, :, 2]
    v0, v1, v2 = v[:, :, 0], v[:, :, 1], v[:, :, 2]
    w0, w1, w2 = w[:, :, 0], w[:, :, 1], w[:, :, 2]
    cvw0 = v1 * w2 - v2 * w1
    cvw1 = v2 * w0 - v0 * w2
    cvw2 = v0 * w1 - v1 * w0
    A = u0 * cvw0 + u1 * cvw1 + u2 * cvw2
    B = (
        1.0
        + (u0 * v0 + u1 * v1 + u2 * v2)
        + (v0 * w0 + v1 * w1 + v2 * w2)
        + (w0 * u0 + w1 * u1 + w2 * u2)
    )
    omega = 2.0 * np.arctan2(A, B)
    if not need_grad:
        return omega, None, None, None
    denom = A * A + B * B
    # d(atan2(A,B)) = (B dA - A dB)/(A^2+B^2);  Omega = 2*atan2.
    cwu = np.stack([w1 * u2 - w2 * u1, w2 * u0 - w0 * u2, w0 * u1 - w1 * u0], axis=-1)
    cuv = np.stack([u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0], axis=-1)
    cvw = np.stack([cvw0, cvw1, cvw2], axis=-1)
    f = (2.0 / denom)[:, :, None]
    gu = f * (B[:, :, None] * cvw - A[:, :, None] * (v + w))
    gv = f * (B[:, :, None] * cwu - A[:, :, None] * (u + w))
    gw = f * (B[:, :, None] * cuv - A[:, :, None] * (u + v))
    return omega, gu, gv, gw


def qgt_from_dhat(dhat: np.ndarray) -> np.ndarray:
    """3-channel bounded discrete QGT ``(N,N,3)`` from a unit field ``dhat``."""
    dhat = np.asarray(dhat, dtype=np.float64)
    ch0 = 0.5 * (1.0 - np.sum(dhat * np.roll(dhat, -1, axis=0), axis=-1))
    ch1 = 0.5 * (1.0 - np.sum(dhat * np.roll(dhat, -1, axis=1), axis=-1))
    u00 = dhat
    u10 = np.roll(dhat, -1, axis=0)
    u01 = np.roll(dhat, -1, axis=1)
    u11 = np.roll(u10, -1, axis=1)
    omega1, _, _, _ = _solid_angle_and_grads(u00, u10, u11, need_grad=False)
    omega2, _, _, _ = _solid_angle_and_grads(u00, u11, u01, need_grad=False)
    f12 = -0.5 * (omega1 + omega2)
    return np.stack([ch0, ch1, f12 / np.pi], axis=-1)


def qwz_qgt_forward(theta, tables: QWZTables, eps: float = 1e-12, need_grad: bool = True):
    """Return ``(x_qgt, cache)`` with ``x_qgt`` of shape ``(N,N,3)``.

    With ``need_grad=True`` the solid-angle gradients
    ``(gu1, gv1, gw1, gu2, gv2, gw2)`` are computed once and cached so
    :func:`qwz_qgt_vjp` reuses them with zero recomputation.  With
    ``need_grad=False`` gradient terms are skipped completely.
    """
    dhat, dhat_cache = qwz_dhat_forward(theta, tables, eps=eps)
    cache = {"dhat": dhat, "dhat_cache": dhat_cache, "eps": float(eps)}
    if not need_grad:
        return qgt_from_dhat(dhat), cache
    ch0 = 0.5 * (1.0 - np.sum(dhat * np.roll(dhat, -1, axis=0), axis=-1))
    ch1 = 0.5 * (1.0 - np.sum(dhat * np.roll(dhat, -1, axis=1), axis=-1))
    u10 = np.roll(dhat, -1, axis=0)
    u01 = np.roll(dhat, -1, axis=1)
    u11 = np.roll(u10, -1, axis=1)
    o1, gu1, gv1, gw1 = _solid_angle_and_grads(dhat, u10, u11, need_grad=True)
    o2, gu2, gv2, gw2 = _solid_angle_and_grads(dhat, u11, u01, need_grad=True)
    x = np.stack([ch0, ch1, -0.5 * (o1 + o2) / np.pi], axis=-1)
    cache.update({"gu1": gu1, "gv1": gv1, "gw1": gw1, "gu2": gu2, "gv2": gv2, "gw2": gw2})
    return x, cache


def qwz_qgt_vjp(grad_qgt, cache, tables: QWZTables) -> np.ndarray:
    """Exact VJP of ``qwz_qgt_forward`` back to ``grad_theta``."""
    grad_qgt = np.asarray(grad_qgt, dtype=np.float64)
    dhat = cache["dhat"]
    g0, g1, g2 = grad_qgt[:, :, 0], grad_qgt[:, :, 1], grad_qgt[:, :, 2]
    grad_dhat = np.zeros_like(dhat)
    # FS links: x0[i] = 0.5(1 - dhat[i].dhat[i+ex]); adjoint rolls back.
    grad_dhat += -0.5 * g0[:, :, None] * np.roll(dhat, -1, axis=0)
    grad_dhat += -0.5 * np.roll(g0, 1, axis=0)[:, :, None] * np.roll(dhat, 1, axis=0)
    grad_dhat += -0.5 * g1[:, :, None] * np.roll(dhat, -1, axis=1)
    grad_dhat += -0.5 * np.roll(g1, 1, axis=1)[:, :, None] * np.roll(dhat, 1, axis=1)
    # Berg-Luescher triangles: ch2 = F12/pi, F12 = -(Omega1+Omega2)/2.
    alpha = g2 * (-0.5 / np.pi)  # upstream coeff per solid angle
    u00 = dhat
    u10 = np.roll(dhat, -1, axis=0)
    u01 = np.roll(dhat, -1, axis=1)
    u11 = np.roll(u10, -1, axis=1)
    if "gu1" in cache and "gu2" in cache:
        gu1, gv1, gw1, gu2, gv2, gw2 = cache["gu1"], cache["gv1"], cache["gw1"], cache["gu2"], cache["gv2"], cache["gw2"]
    else:
        _, gu1, gv1, gw1 = _solid_angle_and_grads(u00, u10, u11)
        _, gu2, gv2, gw2 = _solid_angle_and_grads(u00, u11, u01)
    a3 = alpha[:, :, None]
    grad_dhat += a3 * (gu1 + gu2)  # u00 at (i,j)
    grad_dhat += np.roll(a3 * gv1, 1, axis=0)  # u10 at (i+1,j)
    grad_dhat += np.roll(a3 * (gw1 + gv2), (1, 1), axis=(0, 1))  # u11 at (i+1,j+1)
    grad_dhat += np.roll(a3 * gw2, 1, axis=1)  # u01 at (i,j+1)
    return qwz_dhat_vjp(grad_dhat, cache["dhat_cache"], tables)


# ---------------------------------------------------------------------------
# PyTorch reference helpers (float64 autograd), mirroring the numpy formulas.
# ---------------------------------------------------------------------------

def _tables_torch(tables: QWZTables):
    return (
        torch.as_tensor(tables.sin_nk, dtype=torch.float64),
        torch.as_tensor(tables.cos_nk, dtype=torch.float64),
        torch.as_tensor(tables.cos_k, dtype=torch.float64),
    )


def qwz_dhat_torch(theta_t, tables: QWZTables, eps: float = 1e-12):
    """Torch ``dhat(theta)`` of shape ``(N,N,3)`` (float64, differentiable)."""
    theta_t = torch.as_tensor(theta_t, dtype=torch.float64)
    sin_nk, cos_nk, cos_k = _tables_torch(tables)
    H = tables.H
    a, b, c = theta_t[0:H], theta_t[H : 2 * H], theta_t[2 * H : 3 * H]
    e, m = theta_t[3 * H], theta_t[3 * H + 1]
    dx_1d = a @ sin_nk
    dy_1d = b @ sin_nk
    dz_1d = c @ cos_nk
    dz = m + dz_1d[:, None] + dz_1d[None, :] + e * cos_k[:, None] * cos_k[None, :]
    d = torch.stack(
        [dx_1d[:, None].expand(tables.N, tables.N), dy_1d[None, :].expand(tables.N, tables.N), dz],
        dim=-1,
    )
    norm = torch.sqrt(torch.sum(d * d, dim=-1))
    return d / (norm[:, :, None] + float(eps))


def _solid_angle_torch(u, v, w):
    triple = torch.sum(u * torch.cross(v, w, dim=-1), dim=-1)
    denom = (
        1.0
        + torch.sum(u * v, dim=-1)
        + torch.sum(v * w, dim=-1)
        + torch.sum(w * u, dim=-1)
    )
    return 2.0 * torch.atan2(triple, denom)


def qwz_qgt_torch(theta_t, tables: QWZTables, eps: float = 1e-12):
    """Torch 3-channel QGT of shape ``(N,N,3)`` (float64, differentiable)."""
    dhat = qwz_dhat_torch(theta_t, tables, eps=eps)
    ch0 = 0.5 * (1.0 - torch.sum(dhat * torch.roll(dhat, -1, dims=0), dim=-1))
    ch1 = 0.5 * (1.0 - torch.sum(dhat * torch.roll(dhat, -1, dims=1), dim=-1))
    u10 = torch.roll(dhat, -1, dims=0)
    u01 = torch.roll(dhat, -1, dims=1)
    u11 = torch.roll(u10, -1, dims=1)
    omega1 = _solid_angle_torch(dhat, u10, u11)
    omega2 = _solid_angle_torch(dhat, u11, u01)
    f12 = -0.5 * (omega1 + omega2)
    return torch.stack([ch0, ch1, f12 / np.pi], dim=-1)

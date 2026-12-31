"""Generalised QWZ model (Eq. (12)) and exact / lattice Chern numbers.

Parameter layout for harmonic cutoff ``H`` (length ``3H+2``)::

    a = theta[0:H], b = theta[H:2H], c = theta[2H:3H], e = theta[3H], m = theta[3H+1]
    d_x = sum_n a_n sin(n k_x)
    d_y = sum_n b_n sin(n k_y)
    d_z = m + sum_n c_n (cos(n k_x) + cos(n k_y)) + e cos(k_x) cos(k_y)

Chern-number sign convention: ``C`` is the Chern number of the *occupied*
(lower) band of ``H(k) = d(k) . sigma``.  With ``deg(dhat)`` the degree of
``dhat: T^2 -> S^2``, ``C = -deg(dhat)``.  Eq. (E1) of the paper is the
preimage count of the north pole, ``C = -sum_{d_z>0} sgn d_x' sgn d_y'``.
The Berg-Luescher lattice sum below uses CCW plaquette triangles
``(i,j)->(i+1,j)->(i+1,j+1)`` and ``(i,j)->(i+1,j+1)->(i,j+1)`` in
``(k_x, k_y)``; their solid angles sum to ``4*pi*deg(dhat)``, so with the
plaquette Berry flux ``F12 = -(Omega_1+Omega_2)/2`` (lower band),
``C = sum(F12)/(2*pi) = -sum(Omega)/(4*pi)``.  Both routes are tested to
agree on the exact sign at every test point.
"""

from __future__ import annotations

import numpy as np

_HARM_CACHE: dict[int, np.ndarray] = {}


def _harm(H: int) -> np.ndarray:
    n = _HARM_CACHE.get(int(H))
    if n is None:
        n = np.arange(1, int(H) + 1, dtype=np.float64)
        _HARM_CACHE[int(H)] = n
    return n


def _infer_H(theta: np.ndarray, H: int | None) -> int:
    n = int(np.asarray(theta).shape[0])
    if H is not None and n == 3 * int(H) + 2:
        return int(H)
    if (n - 2) % 3 != 0 or n < 5:
        raise ValueError(f"theta length {n} is not of the form 3H+2")
    return (n - 2) // 3


def unpack_theta(theta, H: int | None = None):
    """Unpack ``theta`` into ``(a, b, c, e, m)`` (sequences length H)."""
    theta = np.asarray(theta, dtype=np.float64).ravel()
    H = _infer_H(theta, H)
    return theta[0:H], theta[H : 2 * H], theta[2 * H : 3 * H], float(theta[3 * H]), float(theta[3 * H + 1])


def _sin_poly(k: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    coeffs = np.asarray(coeffs, dtype=np.float64)
    return np.sin(np.asarray(k)[..., None] * _harm(len(coeffs))) @ coeffs


def _sin_poly_deriv(k: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    coeffs = np.asarray(coeffs, dtype=np.float64)
    n = _harm(len(coeffs))
    return np.cos(np.asarray(k)[..., None] * n) @ (n * coeffs)


def sin_poly_roots_chebyshev(coeffs) -> np.ndarray:
    """All distinct real roots in ``[0, 2*pi)`` of ``sum_{n=1}^H c_n sin(nk)``.

    ``0`` and ``pi`` (from the ``sin k`` factor) are always included unless
    ``f`` is identically zero (empty result).  Trailing coefficients below
    ``1e-14 * max|c|`` are trimmed; the remaining polynomial
    ``P(x) = sum_j c_{j+1} U_j(x)`` (``x = cos k``, ``U_j`` Chebyshev 2nd
    kind) of degree ``m = H_eff - 1`` is solved via its ``m x m`` colleague
    matrix (super/sub-diagonal 1/2, last row ``0.5*delta_{j,m-2} -
    c_{j+1}/(2 c_{m+1})``), eigenvalues are filtered to the real interval,
    mapped ``k = arccos(x)``, ``2*pi - k``, polished by 2 Newton steps and
    deduplicated within ``1e-9``.
    """
    c = np.asarray(coeffs, dtype=np.float64).ravel()
    if c.size == 0:
        return np.empty(0)
    cmax = float(np.max(np.abs(c))) if c.size else 0.0
    if cmax == 0.0:
        return np.empty(0)
    keep = np.where(np.abs(c) >= 1e-14 * cmax)[0]
    H_eff = int(keep[-1]) + 1 if keep.size else 1
    c = c[:H_eff]
    m = H_eff - 1
    roots = [0.0, float(np.pi)]
    if m >= 1:
        A = np.zeros((m, m), dtype=np.float64)
        if m > 1:
            idx = np.arange(m - 1)
            A[idx, idx + 1] = 0.5
            if m > 2:
                r = np.arange(1, m - 1)
                A[r, r - 1] = 0.5
        # Last row: 0.5*delta_{j,m-2} - c_{j+1}/(2 c_{m+1})  (1-based c).
        A[m - 1, :] = -c[:m] / (2.0 * c[m])
        if m >= 2:
            A[m - 1, m - 2] += 0.5
        lam = np.linalg.eigvals(A)
        real = np.isfinite(lam.real) & (np.abs(lam.imag) < 1e-8)
        xs = lam.real[real]
        xs = xs[(-1.0 + 1e-11 < xs) & (xs < 1.0 - 1e-11)]
        if xs.size:
            k0 = np.arccos(np.clip(xs, -1.0, 1.0))
            kk = np.concatenate([k0, 2.0 * np.pi - k0])
            # Vectorised 2-step Newton polish over all interior roots at once.
            n_h = _harm(len(c))
            for _ in range(2):
                ang = kk[:, None] * n_h[None, :]
                fp = np.sin(ang) @ c
                dfp = np.cos(ang) @ (n_h * c)
                kk = kk - np.where(dfp != 0.0, fp / np.where(dfp != 0.0, dfp, 1.0), 0.0)
            roots.extend(np.mod(kk, 2.0 * np.pi).tolist())
    roots_arr = np.sort(np.asarray(roots, dtype=np.float64))
    if roots_arr.size:
        keep = np.empty(roots_arr.size, dtype=bool)
        keep[0] = True
        keep[1:] = np.diff(roots_arr) > 1e-9
        roots_arr = roots_arr[keep]
        # Circular dedup across the 0 / 2*pi seam.
        if roots_arr.size > 1 and (roots_arr[0] + 2.0 * np.pi - roots_arr[-1]) < 1e-9:
            roots_arr = roots_arr[:-1]
    return roots_arr


def _dz_at(kx: np.ndarray, ky: np.ndarray, c, e: float, m: float) -> np.ndarray:
    n = _harm(len(c))
    cx = np.cos(np.asarray(kx)[:, None] * n[None, :]) @ c
    cy = np.cos(np.asarray(ky)[:, None] * n[None, :]) @ c
    return m + cx[:, None] + cy[None, :] + e * np.cos(kx)[:, None] * np.cos(ky)[None, :]


def chern_exact_chebyshev(theta, H: int = 16):
    """Exact Chern number via Eq. (E1) signed root-grid count.

    Returns ``(C, min_abs_dz)`` where ``min_abs_dz`` is the smallest
    ``|d_z|`` on the joint zero grid of ``d_x, d_y`` (a phase-boundary
    proximity diagnostic; ``inf`` when ``d_x`` or ``d_y`` vanish
    identically, in which case ``C = 0``).
    """
    theta = np.asarray(theta, dtype=np.float64).ravel()
    H = _infer_H(theta, H)
    a, b, c, e, m = unpack_theta(theta, H)
    if float(np.max(np.abs(a))) < 1e-14 or float(np.max(np.abs(b))) < 1e-14:
        return 0, float("inf")
    kx = sin_poly_roots_chebyshev(a)
    ky = sin_poly_roots_chebyshev(b)
    if kx.size == 0 or ky.size == 0:
        return 0, float("inf")
    dpx = _sin_poly_deriv(kx, a)
    dpy = _sin_poly_deriv(ky, b)
    dz = _dz_at(kx, ky, c, e, m)
    mask = dz > 0.0
    signs = np.sign(dpx)[:, None] * np.sign(dpy)[None, :]
    C = -int(np.sum(signs[mask]))
    return C, float(np.min(np.abs(dz)))


def _solid_angle(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Solid angle ``2*atan2(u.(v x w), 1+u.v+v.w+w.u)`` (last-axis vectors)."""
    # Inlined 3-component cross product v x w (no np.cross).
    triple = (
        u[..., 0] * (v[..., 1] * w[..., 2] - v[..., 2] * w[..., 1])
        + u[..., 1] * (v[..., 2] * w[..., 0] - v[..., 0] * w[..., 2])
        + u[..., 2] * (v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0])
    )
    denom = (
        1.0
        + np.sum(u * v, axis=-1)
        + np.sum(v * w, axis=-1)
        + np.sum(w * u, axis=-1)
    )
    return 2.0 * np.arctan2(triple, denom)


def chern_fhs(theta, N: int, H: int = 16, chunk_rows: int = 128) -> int:
    """Gauge-invariant lattice Chern number (Berg-Luescher / FHS).

    Uniform ``N x N`` grid ``k_j = 2*pi*j/N``; plaquettes are triangulated
    as ``(i,j)->(i+1,j)->(i+1,j+1)`` and ``(i,j)->(i+1,j+1)->(i,j+1)``
    (periodic).  Rows are processed in chunks of ``chunk_rows`` so large
    ``N`` (e.g. 768) needs little RAM.  Returns
    ``round(-sum(Omega)/(4*pi))`` -- equivalently ``round(sum(F12)/(2*pi))``
    with plaquette Berry flux ``F12 = -(Omega_1+Omega_2)/2`` -- matching
    the sign of :func:`chern_exact_chebyshev` (occupied-band convention).
    """
    theta = np.asarray(theta, dtype=np.float64).ravel()
    H = _infer_H(theta, H)
    a, b, c, e, m = unpack_theta(theta, H)
    k = 2.0 * np.pi * np.arange(N) / float(N)
    n = _harm(H)
    sin_nk = np.sin(n[:, None] * k[None, :])  # (H, N)
    cos_nk = np.cos(n[:, None] * k[None, :])
    dx_1d = a @ sin_nk
    dy_1d = b @ sin_nk
    dzx_1d = c @ cos_nk
    cos_k = np.cos(k)

    total = 0.0
    start = 0
    while start < N:
        stop = min(N, start + int(chunk_rows))
        # Vectorised over the whole chunk (plus wrap row) at once.
        rows_idx = np.arange(start, stop + 1) % N
        dx = dx_1d[rows_idx][:, None]
        dz = (
            m
            + dzx_1d[rows_idx][:, None]
            + dzx_1d[None, :]
            + e * cos_k[rows_idx][:, None] * cos_k[None, :]
        )
        norm = np.sqrt(dx * dx + dy_1d[None, :] ** 2 + dz * dz)
        block = np.empty((rows_idx.size, N, 3), dtype=np.float64)
        block[:, :, 0] = dx / norm
        block[:, :, 1] = dy_1d[None, :] / norm
        block[:, :, 2] = dz / norm
        u00 = block[:-1]
        u10 = block[1:]
        u01 = np.roll(u00, -1, axis=1)
        u11 = np.roll(u10, -1, axis=1)
        total += float(np.sum(_solid_angle(u00, u10, u11)))
        total += float(np.sum(_solid_angle(u00, u11, u01)))
        start = stop
    return int(round(-total / (4.0 * np.pi)))

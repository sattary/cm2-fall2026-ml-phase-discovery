"""Transverse-field Ising chain: sparse operators and Epstein derivatives.

Hamiltonian (open boundaries)::

    H(g) = -sum_{i=1}^{L-1} sigma_i^z sigma_{i+1}^z + g sum_{i=1}^L sigma_i^x,
    dH/dg = sum_i sigma_i^x  (=: H_x).

Gradient convention (important): wavefunctions are real and losses are real
scalars ``L(psi)``.  ``grad_psi`` is the *real Euclidean* gradient defined by
``dL = grad_psi^T dpsi`` (no Wirtinger formalism, hence no factor of 2).
With ``P0 = |psi0><psi0|`` and ``(+)`` the pseudoinverse on ``psi0^perp``,

    |d_g psi0> = -(H - E0)^+ (I - P0) H_x |psi0>,
    dL/dg = grad_psi^T |d_g psi0> = lambda^T H_x |psi0>,

where ``lambda`` solves ``(H - E0)|lambda> = -(I - P0)|grad_psi>``.
There is **no** extra factor of 2 for real vectors.  The Cauchy-Schwarz
bound is ``|dL/dg| <= ||(I-P0) grad_psi||_2 * sqrt(g_gg)``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch


def _canonical_sign(psi: np.ndarray) -> np.ndarray:
    """Flip sign so the largest-magnitude entry is positive."""
    psi = np.asarray(psi, dtype=np.float64)
    idx = int(np.argmax(np.abs(psi)))
    if psi[idx] < 0.0:
        psi = -psi
    return psi


def tfim_sparse_ops(L: int) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix, np.ndarray]:
    """Return ``(H_z, H_x, flip_idx)`` for an open chain of ``L`` sites.

    ``H_z = -sum_i sigma_i^z sigma_{i+1}^z`` (diagonal) and
    ``H_x = sum_i sigma_i^x`` are float64 CSR matrices of shape
    ``(2**L, 2**L)``.  ``flip_idx[s] = s ^ (2**L - 1)`` indexes the global
    spin-flip parity ``P_x = prod_i sigma_i^x``: ``(P_x psi)[s] = psi[flip_idx[s]]``.
    Bit ``i`` of a basis index encodes site ``i`` (0 -> eigenvalue +1 of Z).
    """
    if L < 1:
        raise ValueError("L must be >= 1")
    dim = 1 << L
    idx = np.arange(dim)
    # Spin-z eigenvalues s_i(idx) = +1 if bit i is 0 else -1.
    bits = ((idx[:, None] >> np.arange(L)[None, :]) & 1).astype(np.float64)
    spins = 1.0 - 2.0 * bits
    if L > 1:
        diag_z = -np.sum(spins[:, :-1] * spins[:, 1:], axis=1)
    else:
        diag_z = np.zeros(dim)
    H_z = scipy.sparse.csr_matrix(
        scipy.sparse.diags(diag_z.astype(np.float64), format="csr")
    )
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for i in range(L):
        flipped = idx ^ (1 << i)
        rows.append(flipped)
        cols.append(idx)
    data = np.ones(L * dim, dtype=np.float64)
    H_x = scipy.sparse.csr_matrix(
        (data, (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim)
    )
    flip_idx = idx ^ ((1 << L) - 1)
    return H_z, H_x, flip_idx


def tfim_dense_torch(L: int, g_tensor):
    """Dense ground state of the TFIM via ``torch.linalg.eigh``.

    Args:
        L: number of sites.
        g_tensor: scalar (0-dim) torch tensor, ideally float64; may require grad.

    Returns:
        ``(evals, psi0)`` in float64, with ``psi0`` sign-canonicalised
        (largest-magnitude entry positive).
    """
    H_z, H_x, _ = tfim_sparse_ops(L)
    Hz = torch.from_numpy(H_z.toarray().astype(np.float64))
    Hx = torch.from_numpy(H_x.toarray().astype(np.float64))
    g = torch.as_tensor(g_tensor, dtype=torch.float64)
    H = Hz + g * Hx
    evals, evecs = torch.linalg.eigh(H)
    psi0 = evecs[:, 0]
    with torch.no_grad():
        idx = int(torch.argmax(torch.abs(psi0)).item())
        factor = 1.0 if float(psi0[idx].detach()) >= 0.0 else -1.0
    psi0 = psi0 * factor
    return evals, psi0


def _projected_cg(
    H,
    E0: float,
    psi0: np.ndarray,
    rhs: np.ndarray,
    flip_idx: np.ndarray | None = None,
    parity_sign: float | None = None,
) -> np.ndarray:
    """Solve ``(H-E0) x = rhs`` on ``psi0^perp`` (and ``psi0``'s parity sector).

    Projecting onto ``psi0``'s spin-flip parity sector eliminates the
    exponentially degenerate opposite-parity SSB state (Delta E_odd ~ |g|^L)
    that never couples to ``H_x |psi0>`` but otherwise destroys CG conditioning.
    """
    dim = psi0.shape[0]

    def proj(v: np.ndarray) -> np.ndarray:
        if flip_idx is not None and parity_sign is not None:
            v = 0.5 * (v + parity_sign * v[flip_idx])
        return v - psi0 * float(np.dot(psi0, v))

    def matvec(v: np.ndarray) -> np.ndarray:
        vp = proj(v)
        wp = proj(H @ vp - E0 * vp)
        return wp + (v - vp)

    op = scipy.sparse.linalg.LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    rhs_perp = proj(rhs)
    if float(np.linalg.norm(rhs_perp)) == 0.0:
        return np.zeros_like(psi0)
    sol, info = scipy.sparse.linalg.cg(op, rhs_perp, rtol=1e-13, atol=0.0, maxiter=max(1000, 4 * dim))
    if info != 0:
        resid = rhs_perp - matvec(sol)
        corr, info2 = scipy.sparse.linalg.cg(
            op, resid, rtol=1e-13, atol=0.0, x0=np.zeros_like(sol), maxiter=max(1000, 4 * dim)
        )
        sol = sol + corr
        if info2 != 0:
            raise RuntimeError(f"projected CG did not converge (info={info}, refinement={info2})")
    return proj(sol)


def tfim_epstein_state(L: int, g: float, ops=None) -> dict:
    """Exact ground state and Epstein derivative ``d psi0 / dg`` via sparse CG.

    Uses ``scipy.sparse.linalg.eigsh(k=6, which='SA', tol=1e-13)`` (dense
    fallback only for ``2**L <= 8``) and solves
    ``(H-E0)|d_g psi0> = -(I-P0) H_x |psi0>`` by projected CG
    (``rtol=1e-13, atol=0.0``).

    Returns a dict with keys: ``psi0``, ``dpsi_dg``, ``E0``, ``g_gg``
    (quantum metric / fidelity susceptibility ``||d_g psi0||^2``), ``evals``,
    ``parities`` (``<psi_m|P_x|psi_m>`` per computed state), ``psi_odd``,
    ``gap_odd``/``gap_even`` (gaps from ``E0`` to the lowest *excited* state
    in each parity sector; ``inf`` if absent among the computed states),
    and ``parity_forbidden`` (``|<psi_odd|H_x|psi0>|``, exactly zero by
    parity when ``psi0`` is even, as here ``[H_x, P_x] = 0``).
    """
    if ops is None:
        H_z, H_x, flip_idx = tfim_sparse_ops(L)
    else:
        H_z, H_x, flip_idx = ops
    H = (H_z + float(g) * H_x).tocsr().astype(np.float64)
    dim = H.shape[0]
    if dim <= 8:
        evals_all, evecs_all = np.linalg.eigh(H.toarray())
        evals = evals_all[: min(6, dim)]
        evecs = evecs_all[:, : min(6, dim)]
    else:
        evals, evecs = scipy.sparse.linalg.eigsh(H, k=6, which="SA", tol=1e-13)
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
    evals = np.asarray(evals, dtype=np.float64)
    evecs = np.asarray(evecs, dtype=np.float64)
    for m in range(evecs.shape[1]):
        evecs[:, m] = _canonical_sign(evecs[:, m])
    E0 = float(evals[0])
    psi0 = evecs[:, 0].copy()
    p0_raw = float(np.dot(psi0, psi0[flip_idx]))
    # Enforce exact parity eigenstate (prevents machine-epsilon SSB odd mixing at |g| << 1).
    p_target = 1.0 if p0_raw >= -0.5 else -1.0
    psi_sym = 0.5 * (psi0 + p_target * psi0[flip_idx])
    nrm = float(np.linalg.norm(psi_sym))
    if nrm > 1e-12:
        psi0 = _canonical_sign(psi_sym / nrm)
        evecs[:, 0] = psi0

    parities = np.array(
        [float(np.dot(evecs[:, m], evecs[flip_idx, m])) for m in range(evecs.shape[1])]
    )

    def sector_gap_and_state(is_odd: bool):
        for m in range(1, evecs.shape[1]):  # excited states only
            if (parities[m] < -0.5) == is_odd and abs(parities[m]) > 0.5:
                return float(evals[m] - E0), evecs[:, m].copy()
        return float("inf"), None

    gap_even, _psi_even = sector_gap_and_state(False)
    gap_odd, psi_odd = sector_gap_and_state(True)
    if psi_odd is not None:
        # Enforce exact odd parity (eliminates machine-epsilon SSB mixing at |g| << 1).
        psi_odd_pure = 0.5 * (psi_odd - psi_odd[flip_idx])
        nrm_o = float(np.linalg.norm(psi_odd_pure))
        if nrm_o > 1e-12:
            psi_odd = psi_odd_pure / nrm_o
        parity_forbidden = float(abs(np.dot(psi_odd, H_x @ psi0)))
    else:
        parity_forbidden = 0.0

    p0 = float(parities[0])
    p_sign = (1.0 if p0 >= 0.0 else -1.0) if abs(p0) > 0.5 else None
    rhs = -(H_x @ psi0)
    dpsi = _projected_cg(H, E0, psi0, rhs, flip_idx=flip_idx, parity_sign=p_sign)
    g_gg = float(np.dot(dpsi, dpsi))
    return {
        "psi0": psi0,
        "dpsi_dg": dpsi,
        "E0": E0,
        "g_gg": g_gg,
        "quantum_metric": g_gg,
        "evals": evals,
        "parities": parities,
        "psi_odd": psi_odd,
        "gap_odd": gap_odd,
        "gap_even": gap_even,
        "parity_forbidden": parity_forbidden,
        "parity_forbidden_abs": parity_forbidden,
        "H_x_psi0_norm": float(np.linalg.norm(H_x @ psi0)),
    }


def tfim_epstein_adjoint(H, E0: float, psi0: np.ndarray, grad_psi: np.ndarray, H_x=None, L: int | None = None) -> float:
    """Adjoint Epstein derivative ``dL/dg`` for a real scalar loss ``L(psi)``.

    Solves ``(H-E0)|lambda> = -(I-P0)|grad_psi>`` by projected CG and returns
    ``lambda^T H_x |psi0>``.

    Convention: ``grad_psi`` is the real Euclidean gradient with
    ``dL = grad_psi^T dpsi``.  Hence the result has **no factor of 2** and
    obeys ``|dL/dg| <= ||(I-P0) grad_psi||_2 * sqrt(g_gg)``.  (A complex
    Wirtinger gradient ``dL/dpsi*`` would introduce the familiar factor 2;
    that convention is *not* used here.)

    ``H_x`` defaults to the TFIM operator inferred from ``len(psi0)`` (or
    ``L`` if given), since ``dH/dg = sum_i sigma_i^x`` is fixed by the model.
    """
    psi0 = np.asarray(psi0, dtype=np.float64)
    grad_psi = np.asarray(grad_psi, dtype=np.float64)
    L_eff = L
    if L_eff is None:
        L_eff = int(round(np.log2(psi0.shape[0])))
        if (1 << L_eff) != psi0.shape[0]:
            raise ValueError("cannot infer L from len(psi0); pass H_x explicitly")
    if H_x is None:
        _, H_x, flip_idx = tfim_sparse_ops(L_eff)
    else:
        flip_idx = np.arange(1 << L_eff, dtype=np.int64) ^ ((1 << L_eff) - 1)
    p0 = float(np.dot(psi0, psi0[flip_idx]))
    p_sign = (1.0 if p0 >= 0.0 else -1.0) if abs(p0) > 0.5 else None
    lam = _projected_cg(H, float(E0), psi0, -grad_psi, flip_idx=flip_idx, parity_sign=p_sign)
    return float(np.dot(lam, H_x @ psi0))

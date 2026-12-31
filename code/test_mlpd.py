"""Standalone verification script for the mlpd package (6 gates).

Run:  python test_mlpd.py
Exits non-zero (AssertionError) on the first failed gate.
"""

from __future__ import annotations

import numpy as np
import torch

import run_chern50  # noqa: F401  (import gate for the CLI runner)
from mlpd.autonomous_np import MLPAutoencoderNP, run_chern50_search, trail_repulsion_and_grad
from mlpd.chern import chern_exact_chebyshev, chern_fhs
from mlpd.qwz import (
    make_qwz_tables,
    qgt_from_dhat,
    qwz_d_vec,
    qwz_dhat_forward,
    qwz_dhat_torch,
    qwz_dhat_vjp,
    qwz_qgt_forward,
    qwz_qgt_torch,
    qwz_qgt_vjp,
    qwz_slice_theta,
)
from mlpd.tfim import tfim_dense_torch, tfim_epstein_adjoint, tfim_epstein_state, tfim_sparse_ops


def _err(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def gate1_tfim() -> None:
    rng = np.random.default_rng(20261230)
    worst = 0.0
    for L, g in [(6, 0.5), (6, 1.0), (6, 1.5), (8, 0.5), (8, 1.5)]:
        st = tfim_epstein_state(L, g)
        H_z, H_x, _flip = tfim_sparse_ops(L)
        H = (H_z + g * H_x).toarray()
        assert st["parity_forbidden"] < 1e-12, (L, g, st["parity_forbidden"])
        assert abs(st["parities"][0] - 1.0) < 1e-8
        # Dense torch reference.
        gt = torch.tensor(float(g), dtype=torch.float64, requires_grad=True)
        evals_t, psi_t = tfim_dense_torch(L, gt)
        assert abs(float(evals_t[0].detach()) - st["E0"]) < 1e-10
        assert abs(float(torch.dot(psi_t.detach(), torch.from_numpy(st["psi0"])))) > 1 - 1e-10
        dim = 1 << L
        # Linear loss L = c^T psi0 (real Euclidean gradient convention).
        c = rng.standard_normal(dim)
        c /= np.linalg.norm(c)
        (g_lin,) = torch.autograd.grad(torch.dot(torch.from_numpy(c), psi_t), gt, retain_graph=True)
        adj_lin = tfim_epstein_adjoint(H, st["E0"], st["psi0"], c, H_x=H_x)
        proj = float(c @ st["dpsi_dg"])
        # Quadratic loss L = psi0^T A psi0, grad = 2 A psi0.
        A = rng.standard_normal((dim, dim))
        A = (A + A.T) / 2.0
        A /= np.linalg.norm(A)
        At = torch.from_numpy(A)
        (g_quad,) = torch.autograd.grad(psi_t @ At @ psi_t, gt, retain_graph=True)
        grad_quad = 2.0 * (A @ st["psi0"])
        adj_quad = tfim_epstein_adjoint(H, st["E0"], st["psi0"], grad_quad, H_x=H_x)
        for name, torch_val, adj_val in (("lin", float(g_lin.detach()), adj_lin), ("quad", float(g_quad.detach()), adj_quad)):
            e = abs(torch_val - adj_val)
            worst = max(worst, e)
            assert e < 1e-10, (L, g, name, torch_val, adj_val)
        assert abs(float(g_lin.detach()) - proj) < 1e-10
        # Cauchy-Schwarz: |dL/dg| <= ||(I-P0) grad|| * sqrt(g_gg)  (no factor 2).
        for grad_vec, adj_val in ((c, adj_lin), (grad_quad, adj_quad)):
            perp = grad_vec - st["psi0"] * float(st["psi0"] @ grad_vec)
            bound = float(np.linalg.norm(perp) * np.sqrt(st["g_gg"]))
            assert abs(adj_val) <= bound + 1e-12, (L, g, adj_val, bound)
        if (L, g) == (6, 0.5):
            # Full Jacobian vs torch autograd: quantum metric.
            gt_j = torch.tensor(float(g), dtype=torch.float64, requires_grad=True)
            _ev, psi_j = tfim_dense_torch(L, gt_j)
            jac = np.empty(dim)
            for i in range(dim):
                (gi,) = torch.autograd.grad(psi_j[i], gt_j, retain_graph=True)
                jac[i] = float(gi.detach())
            assert _err(jac, st["dpsi_dg"]) < 1e-10
            assert abs(float(jac @ jac) - st["g_gg"]) < 1e-10
    print(f"PASS gate1 TFIM Epstein/adjoint vs torch (worst err {worst:.2e})")


def gate2_slice_chern() -> None:
    expected = {-2.5: 0, -1.2: -1, -0.25: 3, 0.5: 1, 1.25: -3, 1.75: 1, 2.5: 0}
    for m, C_exp in expected.items():
        th = qwz_slice_theta(m, 1.0, H=2)
        C_exact, _ = chern_exact_chebyshev(th, H=2)
        C_fhs = chern_fhs(th, 64, H=2)
        assert C_exact == C_exp, (m, C_exact, C_exp)
        assert C_fhs == C_exp, (m, C_fhs, C_exp)
    print("PASS gate2 2-harmonic slice Chern values (exact == FHS == expected)")


def gate3_chern50() -> None:
    # 25 random unit-sphere points, rejection-sampled to |d_z|_min > 0.01 on
    # the root grid (well-gapped points whose texture a 512^2 lattice can
    # resolve; near-boundary points are expected FHS failures at any fixed N).
    rng = np.random.default_rng(12345)
    kept: list[tuple[np.ndarray, int, float]] = []
    while len(kept) < 25:
        th = rng.standard_normal(50)
        th /= np.linalg.norm(th)
        C_exact, min_dz = chern_exact_chebyshev(th, H=16)
        if min_dz > 0.01:
            kept.append((th, C_exact, min_dz))
    for th, C_exact, _mdz in kept:
        C_fhs = chern_fhs(th, 512, H=16)
        assert C_fhs == C_exact, (C_exact, C_fhs)
    # Single-harmonic constructions C = +/- n^2.
    for n in (1, 2, 4, 8, 16):
        for m, sign in ((0.5, 1), (-0.5, -1)):
            th = np.zeros(50)
            th[n - 1] = 1.0
            th[16 + n - 1] = 1.0
            th[32 + n - 1] = 1.0
            th[3 * 16 + 1] = m
            C_exact, _ = chern_exact_chebyshev(th, H=16)
            assert C_exact == sign * n * n, (n, m, C_exact)
    # Mass-only safety: d_x = d_y = 0 identically.
    th = np.zeros(50)
    th[-1] = 1.0
    C0, min_dz = chern_exact_chebyshev(th, H=16)
    assert C0 == 0 and np.isinf(min_dz)
    assert chern_fhs(th, 32, H=16) == 0
    print("PASS gate3 H=16 exact vs FHS(512) on 25 points + +/-n^2 + mass-only")


def gate4_nyquist() -> None:
    rng = np.random.default_rng(5)
    theta = rng.standard_normal(50)
    theta /= np.linalg.norm(theta)
    seen: dict[int, tuple[float, float]] = {}
    for N in (32, 33):
        tables = make_qwz_tables(N, 16)
        dhat, cache = qwz_dhat_forward(theta, tables)
        mu = rng.standard_normal(dhat.shape)
        mu /= np.linalg.norm(mu)
        grad = qwz_dhat_vjp(-2.0 * (dhat - mu), cache, tables)  # centroid-loss grad
        seen[N] = (float(grad[15]), float(grad[31]))  # a_16, b_16
    assert abs(seen[32][0]) < 1e-14 and abs(seen[32][1]) < 1e-14, seen[32]
    assert abs(seen[33][0]) > 1e-6 and abs(seen[33][1]) > 1e-6, seen[33]
    print(f"PASS gate4 Nyquist blind spot (N=32 grads {seen[32]}, N=33 {seen[33]})")


def gate5_so3() -> None:
    tables = make_qwz_tables(24, 2)
    theta = qwz_slice_theta(0.7, 0.4, H=2)
    d, _norm = qwz_d_vec(theta, tables)
    x0, cache0 = qwz_qgt_forward(theta, tables)
    # need_grad=True caches solid-angle grads once; need_grad=False skips them.
    assert {"gu1", "gv1", "gw1", "gu2", "gv2", "gw2"} <= set(cache0)
    x_ng, cache_ng = qwz_qgt_forward(theta, tables, need_grad=False)
    assert _err(x_ng, x0) < 1e-13 and "gu1" not in cache_ng
    rng = np.random.default_rng(5)
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    for Rmat in (np.diag([-1.0, -1.0, 1.0]), Q):  # (a,b)->(-a,-b), then random SO(3)
        d_rot = d @ Rmat.T
        n_rot = np.sqrt(np.sum(d_rot * d_rot, axis=-1))
        dhat_rot = d_rot / (n_rot + 1e-12)[:, :, None]
        x_rot = qgt_from_dhat(dhat_rot)
        assert _err(x_rot, x0) < 1e-13, _err(x_rot, x0)
        assert float(np.linalg.norm(dhat_rot - cache0["dhat"])) > 0.5
    print("PASS gate5 SO(3) QGT invariance with non-invariant d-hat")


def _torch_ae(ae: MLPAutoencoderNP, x_t):
    """Torch twin of MLPAutoencoderNP (same weights, float64)."""
    h1 = torch.relu(x_t @ torch.from_numpy(ae.W1) + torch.from_numpy(ae.b1))
    z_raw = h1 @ torch.from_numpy(ae.W2) + torch.from_numpy(ae.b2)
    z = z_raw / (torch.linalg.norm(z_raw, dim=-1, keepdim=True) + 1e-12)
    h2 = torch.relu(z @ torch.from_numpy(ae.W3) + torch.from_numpy(ae.b3))
    x_hat = h2 @ torch.from_numpy(ae.W4) + torch.from_numpy(ae.b4)
    return x_hat, z


def _check_grad(name: str, grad_np: np.ndarray, grad_t) -> float:
    gt = grad_t.detach().numpy() if torch.is_tensor(grad_t) else np.asarray(grad_t)
    err = _err(grad_np, gt)
    rel = err / max(1.0, float(np.max(np.abs(gt))))
    assert err < 1e-10 and rel < 1e-10, (name, err, rel)
    return err


def gate6_backprop() -> None:
    rng = np.random.default_rng(42)
    N, H = 16, 4
    tables = make_qwz_tables(N, H)
    theta = rng.standard_normal(3 * H + 2)
    theta /= np.linalg.norm(theta)
    D = N * N * 3
    ae = MLPAutoencoderNP(D=D, seed=3)
    mu = rng.standard_normal(ae.dz)
    mu /= np.linalg.norm(mu)
    mu_t = torch.from_numpy(mu)
    errs: list[float] = []

    # (a) qwz_dhat centroid loss.
    dhat, dcache = qwz_dhat_forward(theta, tables)
    _L, grad_x = ae.centroid_loss_and_grad_x(dhat.ravel(), mu)
    grad_np = qwz_dhat_vjp(grad_x.reshape(N, N, 3), dcache, tables)
    tt = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    _xh, z_t = _torch_ae(ae, qwz_dhat_torch(tt, tables).reshape(-1))
    (grad_t,) = torch.autograd.grad(-torch.sum((z_t - mu_t) ** 2), tt)
    errs.append(_check_grad("dhat-centroid", grad_np, grad_t))

    # (b) qwz_qgt centroid loss.
    xq, qcache = qwz_qgt_forward(theta, tables)
    _L, grad_x = ae.centroid_loss_and_grad_x(xq.ravel(), mu)
    grad_np = qwz_qgt_vjp(grad_x.reshape(N, N, 3), qcache, tables)
    tt = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    _xh, z_t = _torch_ae(ae, qwz_qgt_torch(tt, tables).reshape(-1))
    (grad_t,) = torch.autograd.grad(-torch.sum((z_t - mu_t) ** 2), tt)
    errs.append(_check_grad("qgt-centroid", grad_np, grad_t))

    # (c) qwz_dhat reconstruction loss (negative MSE point of view).
    _L, grad_x = ae.recon_loss_and_grad_x(dhat.ravel(), loss_type="mse")
    grad_np = qwz_dhat_vjp(grad_x.reshape(N, N, 3), dcache, tables)
    tt = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    x_t = qwz_dhat_torch(tt, tables).reshape(-1)
    xh_t, _z = _torch_ae(ae, x_t)
    (grad_t,) = torch.autograd.grad(-torch.sum((xh_t - x_t) ** 2) / float(D), tt)
    errs.append(_check_grad("dhat-recon", grad_np, grad_t))

    # (d) Trail repulsion.
    th_trail = rng.standard_normal(8)
    trail = th_trail[None, :] + 0.05 * rng.standard_normal((12, 8))
    _val, grad_np = trail_repulsion_and_grad(th_trail, trail, w=0.73, s=0.083)
    tt = torch.tensor(th_trail, dtype=torch.float64, requires_grad=True)
    trail_t = torch.from_numpy(trail)
    loss_t = 0.73 * torch.sum(torch.exp(-torch.sum((tt - trail_t) ** 2, dim=1) / 0.083**2))
    (grad_t,) = torch.autograd.grad(loss_t, tt)
    errs.append(_check_grad("trail", grad_np, grad_t))

    print(f"PASS gate6 numpy VJP/AE vs torch autograd (worst err {max(errs):.2e})")


def smoke_search() -> None:
    assert run_chern50.ARMS and run_chern50.main is not None
    res = run_chern50_search(
        budget=200, seed=0, mode="hybrid", N=16, H=4,
        ae_epochs=3, steps_per_block=10, refresh_k=5, eta=0.05,
        init_samples=10, boot_samples=10, stall_window=3,
    )
    assert res["evaluations"] == 200, res["evaluations"]
    assert len(res["chern_trace"]) == 200 and res["chern_trace"].dtype == np.int16
    assert len(res["starts"]) == 5, len(res["starts"])
    starts = np.stack(res["starts"])
    assert np.allclose(np.linalg.norm(starts, axis=1), 1.0, atol=1e-12)
    assert abs(float(np.linalg.norm(res["theta"])) - 1.0) < 1e-12
    assert all(c <= 200 for c in res["checkpoint_distinct"])
    # qgt defaults: perturbed non-singular start + mse AE loss, exact budget/trace.
    res_q = run_chern50_search(
        budget=60, seed=1, mode="qgt", N=16, H=4,
        ae_epochs=2, steps_per_block=10, refresh_k=5, eta=0.05,
        init_samples=10, boot_samples=10, stall_window=3,
    )
    assert res_q["evaluations"] == 60 and len(res_q["chern_trace"]) == 60
    assert res_q["ae_loss_type"] == "mse" and res_q["init_mode"] == "perturbed"
    assert chern_exact_chebyshev(res_q["theta_init"], 4)[0] == 0
    print("PASS smoke run_chern50_search (hybrid multi-start + qgt defaults, exact budget/trace)")


def main() -> None:
    gate1_tfim()
    gate2_slice_chern()
    gate3_chern50()
    gate4_nyquist()
    gate5_so3()
    gate6_backprop()
    smoke_search()
    print("ALL GATES PASSED")


if __name__ == "__main__":
    main()

"""mlpd: verified core physics + analytical-backprop package.

Modules:
    tfim: 1D TFIM sparse operators, Epstein state/adjoint derivatives.
    chern: generalised QWZ Eq. (12), Chebyshev-exact and FHS Chern numbers.
    qwz: QWZ d-hat / discrete-QGT forward passes with exact numpy VJPs
        and PyTorch autograd references.
    autonomous_np: float64 numpy MLP autoencoder and Chern-50 search.
"""

from .autonomous_np import MLPAutoencoderNP, run_chern50_search, trail_repulsion_and_grad
from .chern import chern_exact_chebyshev, chern_fhs, sin_poly_roots_chebyshev
from .qwz import (
    QWZTables,
    make_qwz_tables,
    qwz_d_vec,
    qwz_dhat_forward,
    qwz_dhat_torch,
    qwz_dhat_vjp,
    qwz_qgt_forward,
    qwz_qgt_torch,
    qwz_qgt_vjp,
    qwz_slice_theta,
)
from .tfim import tfim_dense_torch, tfim_epstein_adjoint, tfim_epstein_state, tfim_sparse_ops

__all__ = [
    "MLPAutoencoderNP",
    "run_chern50_search",
    "trail_repulsion_and_grad",
    "chern_exact_chebyshev",
    "chern_fhs",
    "sin_poly_roots_chebyshev",
    "QWZTables",
    "make_qwz_tables",
    "qwz_d_vec",
    "qwz_dhat_forward",
    "qwz_dhat_torch",
    "qwz_dhat_vjp",
    "qwz_qgt_forward",
    "qwz_qgt_torch",
    "qwz_qgt_vjp",
    "qwz_slice_theta",
    "tfim_dense_torch",
    "tfim_epstein_adjoint",
    "tfim_epstein_state",
    "tfim_sparse_ops",
]

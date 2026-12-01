"""Opt-in chain IMEX linear solvers against the default block Thomas sweep and a dense direct solve.

The implicit stage of the chain IMEX stepper solves (I - gamma dt L) y = x along the Hermite
moments of each twist-and-shift chain. Block cyclic reduction (``GKX_CHAIN_SOLVER=bcr``/``hybrid``)
reorders the elimination and must equal the Thomas sweep to round-off; the Hermite-pair factor
of the implicit drifts (``GKX_IMPLICIT_DRIFT=1``, compact off-diagonal storage) must solve the
block-tridiagonal system it stores. Random systems with the solver's shapes, float64 on the CPU.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gkx.solvers.nonlinear.imex as imex


def _cplx(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


@pytest.mark.parametrize("c, ns, nl, nm, n, mirror", [
    (3, 1, 2, 7, 5, False),
    (2, 1, 3, 9, 4, True),
    (4, 2, 2, 16, 3, False),
    (2, 1, 4, 48, 6, True),
])
def test_cyclic_reduction_equals_thomas(c, ns, nl, nm, n, mirror):
    rng = np.random.default_rng(0)
    with jax.enable_x64():
        diag = jnp.asarray(_cplx(rng, c, ns, nl, nm, n, n) * 3.0)
        d = jnp.asarray(_cplx(rng, c, ns, n, n))
        a_lo, a_up = (jnp.asarray(_cplx(rng, c, ns, nl, nm)) for _ in range(2))
        e_lo, e_up = ((jnp.asarray(_cplx(rng, ns, nm, nl, nl, n)) for _ in range(2)) if mirror
                      else (None, None))
        thomas = imex._thomas_factor(diag, d, a_lo, a_up, e_lo, e_up, 0.05)
        bcr = imex._bcr_factor(diag, d, a_lo, a_up, e_lo, e_up, 0.05)
        x = jnp.asarray(_cplx(rng, c, ns, nl, nm, n))
        y_thomas, y_bcr = imex._thomas_solve(thomas, x), imex._thomas_solve(bcr, x)
        err = float(jnp.linalg.norm(y_thomas - y_bcr) / jnp.linalg.norm(y_thomas))
    assert err < 1e-10


def _structured(rng, c, s, mn, nl, n, kinds):
    """Off-diagonal pair blocks whose four parity sub-blocks have the given storage kinds."""
    h, k = nl * n, 2 * nl * n
    x = np.zeros((c, s, mn, k, k), complex)
    for kind, (pr, pc) in zip(kinds, ((0, 0), (0, 1), (1, 0), (1, 1))):
        sub = np.zeros((c, s, mn, nl, n, nl, n), complex)
        if kind in ("zlocal", "ldiag"):
            z = _cplx(rng, c, s, mn, nl, nl, n)
            if kind == "ldiag":
                z[:, :, :, range(nl), range(nl)] = 0
            for i in range(n):
                sub[:, :, :, :, i, :, i] += z[..., i]
        if kind == "ldiag":
            for l in range(nl):
                sub[:, :, :, l, :, l, :] += _cplx(rng, c, s, mn, n, n)
        if kind == "dense":
            sub = _cplx(rng, c, s, mn, nl, n, nl, n)
        x[..., pr * h:(pr + 1) * h, pc * h:(pc + 1) * h] = sub.reshape(c, s, mn, h, h) * 0.3
    return x


@pytest.mark.parametrize("c, s, nl, nm, n, kinds_lo, kinds_up", [
    (2, 1, 2, 7, 3, ("zlocal", "ldiag", "zero", "zlocal"), ("zlocal", "zero", "ldiag", "zlocal")),
    (3, 2, 3, 10, 4, ("dense",) * 4, ("dense",) * 4),
    (1, 1, 4, 48, 5, ("zlocal", "ldiag", "zero", "zlocal"), ("zlocal", "zero", "ldiag", "zlocal")),
])
def test_hermite_pair_factor_solves_its_system(c, s, nl, nm, n, kinds_lo, kinds_up):
    rng = np.random.default_rng(0)
    mn, k, gdt = -(-nm // 2), 2 * nl * n, 0.07
    a = _cplx(rng, c, s, mn, k, k) * 0.3
    lo, up = _structured(rng, c, s, mn, nl, n, kinds_lo), _structured(rng, c, s, mn, nl, n, kinds_up)
    lo[:, :, 0] = 0
    up[:, :, -1] = 0
    if 2 * mn > nm:  # odd Nm: the padded moment has identity rows and columns
        pad = np.zeros((2, nl, n), bool)
        pad[1] = True
        pad = pad.reshape(-1)
        a[:, :, -1][..., pad, :] = 0
        a[:, :, -1][..., :, pad] = 0
        lo[:, :, -1][..., pad, :] = 0
        up[:, :, -2][..., :, pad] = 0
    x = _cplx(rng, c, s, nl, nm, n)
    with jax.enable_x64():
        blocks = (a, lo, up)
        factor = imex._dense_factor_chunked(blocks, nl, imex._dense_kinds(blocks, nl), gdt)
        y = np.asarray(imex._thomas_solve(factor, jnp.asarray(x)))
    big = np.zeros((c, s, mn * k, mn * k), complex)
    for m in range(mn):
        big[:, :, m * k:(m + 1) * k, m * k:(m + 1) * k] = np.eye(k) - gdt * a[:, :, m]
        if m > 0:
            big[:, :, m * k:(m + 1) * k, (m - 1) * k:m * k] = -gdt * lo[:, :, m]
        if m < mn - 1:
            big[:, :, m * k:(m + 1) * k, (m + 1) * k:(m + 2) * k] = -gdt * up[:, :, m]
    xp = np.pad(x, ((0, 0),) * 3 + ((0, 2 * mn - nm), (0, 0)))
    xv = np.moveaxis(xp.reshape(c, s, nl, mn, 2, n), 2, 4).reshape(c, s, -1)
    yd = np.linalg.solve(big, xv[..., None])[..., 0]
    yd = np.moveaxis(yd.reshape(c, s, mn, 2, nl, n), 4, 2).reshape(c, s, nl, 2 * mn, n)[:, :, :, :nm]
    assert np.linalg.norm(y - yd) / np.linalg.norm(yd) < 1e-10

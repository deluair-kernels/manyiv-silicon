"""Tests for sparse multi-way HDFE absorption, UJIVE with 1-way FE, collinear Z, and leverage-1 guards."""

from __future__ import annotations

import numpy as np
from scipy import linalg as sla

from manyiv_silicon.engine import absorb_hdfe_numpy, fit_manyiv


def test_one_way_hdfe_ujive_matches_explicit_dummy_matrix() -> None:
    """1-way sparse HDFE uses exact P_{F,ii} = 1/n_g; UJIVE must match explicit dummy matrix W to < 1e-11."""
    rng = np.random.default_rng(31415)
    n, k, n_g = 240, 12, 18
    g = rng.integers(0, n_g, size=n, dtype=np.int64)
    # Ensure every group has >= 3 obs
    g[: n_g * 3] = np.repeat(np.arange(n_g), 3)
    w_dummies = np.eye(n_g)[g]
    fe_eff = rng.standard_normal(n_g) * 3.0
    z = rng.standard_normal((n, k))
    u = rng.standard_normal(n)
    x = z @ np.full(k, 0.25) + 0.5 * fe_eff[g] + 0.7 * u + 0.7 * rng.standard_normal(n)
    y = 1.8 * x + fe_eff[g] + 0.8 * u + 0.6 * rng.standard_normal(n)

    fit_fe_np = fit_manyiv(y, x, z, fe_groups=[g], include_lasso_ridge=False, backend="numpy")
    fit_fe_rs = fit_manyiv(y, x, z, fe_groups=[g], backend="rust")
    fit_dum = fit_manyiv(y, x, z, w=w_dummies, include_lasso_ridge=False, backend="numpy")

    assert fit_fe_np.absorbed_dof == n_g
    assert fit_fe_rs.absorbed_dof == n_g
    assert abs(fit_fe_np.ujive.beta - fit_dum.ujive.beta) < 1e-11
    assert abs(fit_fe_rs.ujive.beta - fit_dum.ujive.beta) < 1e-11
    assert abs(fit_fe_np.hful.beta - fit_dum.hful.beta) < 1e-11
    assert abs(fit_fe_rs.hful.beta - fit_dum.hful.beta) < 1e-11
    assert abs(fit_fe_np.jive1.beta - fit_dum.jive1.beta) < 1e-11


def test_two_way_and_three_way_hdfe_matches_dense_projection() -> None:
    rng = np.random.default_rng(271828)
    n, k = 300, 8
    g1 = rng.integers(0, 20, size=n, dtype=np.int64)
    g2 = rng.integers(0, 12, size=n, dtype=np.int64)
    g3 = rng.integers(0, 6, size=n, dtype=np.int64)

    fe_val = 2.0 * (g1 % 7) - 1.5 * (g2 % 5) + 0.9 * g3
    z = rng.standard_normal((n, k))
    x = z @ np.full(k, 0.3) + 0.4 * fe_val + rng.standard_normal(n)
    y = 1.4 * x + fe_val + rng.standard_normal(n)

    # 2-way exact match vs dense dummy projection
    d_mat = np.hstack([np.eye(20)[g1], np.eye(12)[g2]])
    y_dense_res = y - d_mat @ (sla.pinv(d_mat) @ y)
    [y_sparse_res], dof2, _ = absorb_hdfe_numpy([y], [g1, g2])
    assert float(np.max(np.abs(y_sparse_res - y_dense_res))) < 1e-10
    assert dof2 == int(np.linalg.matrix_rank(d_mat))

    # Rust vs NumPy 2-way HDFE parity
    fit_np = fit_manyiv(y, x, z, fe_groups=[g1, g2], backend="numpy")
    fit_rs = fit_manyiv(y, x, z, fe_groups=[g1, g2], backend="rust")
    assert fit_np.absorbed_dof == fit_rs.absorbed_dof == dof2
    assert abs(fit_np.hful.beta - fit_rs.hful.beta) < 1e-10
    assert abs(fit_np.ijive.beta - fit_rs.ijive.beta) < 1e-10
    assert abs(fit_np.f_jk.f_jk - fit_rs.f_jk.f_jk) < 1e-9

    # 3-way HDFE orthogonality in all 3 dimensions
    [y_3res], _, _ = absorb_hdfe_numpy([y], [g1, g2, g3])
    for g, nl in ((g1, 20), (g2, 12), (g3, 6)):
        sums = np.bincount(g, weights=y_3res, minlength=nl)
        assert float(np.max(np.abs(sums))) < 1e-9


def test_rank_deficient_instruments_and_leverage_one_guard() -> None:
    rng = np.random.default_rng(555)
    n = 200
    z_base = rng.standard_normal((n, 6))
    # Add exact linear duplicates + a singleton indicator (P_ii = 1.0 on row 0!)
    singleton = np.zeros(n)
    singleton[0] = 1.0
    z_bad = np.column_stack([z_base, z_base[:, 0] + 2.0 * z_base[:, 1], singleton])
    x = z_base @ np.full(6, 0.35) + rng.standard_normal(n)
    y = 1.5 * x + rng.standard_normal(n)

    fit_np = fit_manyiv(y, x, z_bad, include_lasso_ridge=False, backend="numpy")
    fit_rs = fit_manyiv(y, x, z_bad, backend="rust")

    # Effective rank drops duplicate column (8 -> 7)
    assert fit_np.k_eff == 7
    assert fit_rs.k_eff == 7
    assert fit_np.n_singleton_leverage == 1
    assert np.isfinite(fit_np.jive1.beta) and np.isfinite(fit_rs.jive1.beta)
    assert np.isfinite(fit_np.hful.beta) and np.isfinite(fit_rs.hful.beta)
    assert np.isfinite(fit_np.f_jk.f_jk) and np.isfinite(fit_rs.f_jk.f_jk)
    assert abs(fit_np.hful.beta - fit_rs.hful.beta) < 1e-9

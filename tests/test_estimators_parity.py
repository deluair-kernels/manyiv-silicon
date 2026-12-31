"""Comprehensive econometric parity & Monte Carlo tests against explicit dense N x N textbook formulas."""

from __future__ import annotations

import numpy as np
from scipy import linalg as sla

from manyiv_silicon.engine import bcch_lasso_iv_numpy, fit_manyiv, ridge_jackknife_iv_numpy


def _explicit_nxn_oracle(
    y: np.ndarray, x: np.ndarray, z: np.ndarray, w: np.ndarray, fuller_c: float = 1.0
) -> dict[str, float]:
    """Textbook brute-force O(N^2) dense projection-matrix oracle for small N."""
    n, k = z.shape
    pw = w @ sla.pinv(w)
    mw = np.eye(n) - pw
    y_t = mw @ y
    x_t = mw @ x
    z_t = mw @ z

    p_zt = z_t @ sla.pinv(z_t)
    p_zw = np.hstack([z, w]) @ sla.pinv(np.hstack([z, w]))

    d_zw = np.diag(p_zw)
    d_w = np.diag(pw)
    d_zt = np.diag(p_zt)

    # JIVE1 & JIVE2 (AIK 1999)
    x_j1 = (p_zw @ x - d_zw * x) / (1.0 - d_zw)
    b_j1 = float((x_j1 @ y_t) / (x_j1 @ x_t))
    x_j2 = (p_zw @ x - d_zw * x) / (1.0 - 1.0 / n)
    b_j2 = float((x_j2 @ y_t) / (x_j2 @ x_t))

    # IJIVE (Ackerberg-Devereux 2009)
    x_ij = (p_zt @ x_t - d_zt * x_t) / (1.0 - d_zt)
    b_ij = float((x_ij @ y_t) / (x_ij @ x_t))

    # UJIVE (Kolesár 2013)
    a_zw = np.diag(1.0 / (1.0 - d_zw)) @ (p_zw - np.diag(d_zw))
    a_w = np.diag(1.0 / (1.0 - d_w)) @ (pw - np.diag(d_w))
    b_u = float((x @ ((a_zw - a_w) @ y)) / (x @ ((a_zw - a_w) @ x)))

    # HLIM & HFUL (CSHNW 2012)
    p_breve = p_zt - np.diag(d_zt)
    yt_mat = np.column_stack([y_t, x_t])
    h0 = yt_mat.T @ yt_mat
    h1 = yt_mat.T @ p_breve @ yt_mat
    evals = sla.eigvalsh(h1, h0)
    a_tilde = float(evals[0])
    h_hlim = float(x_t @ p_breve @ x_t - a_tilde * (x_t @ x_t))
    b_hlim = float((x_t @ p_breve @ y_t - a_tilde * (x_t @ y_t)) / h_hlim)

    adj = (1.0 - a_tilde) * fuller_c / n
    a_hat = (a_tilde - adj) / (1.0 - adj)
    h_hful = float(x_t @ p_breve @ x_t - a_hat * (x_t @ x_t))
    b_hful = float((x_t @ p_breve @ y_t - a_hat * (x_t @ y_t)) / h_hful)

    # CSHNW SE for HFUL
    e = y_t - b_hful * x_t
    gamma = float((x_t @ e) / (e @ e))
    xp = x_t - gamma * e
    term1 = float(np.sum(((p_breve @ xp) * e) ** 2))
    w_cr = e * xp
    p_off_sq = p_breve * p_breve
    term2 = float(w_cr @ p_off_sq @ w_cr)
    se_hful = float(np.sqrt(max(term1 + term2, 0.1 * term1)) / abs(h_hful))

    # Mikusheva-Sun F_JK & Jackknife AR at b0 = 1.25
    m_zt = np.eye(n) - p_zt
    w2 = x_t * (m_zt @ x_t) / (1.0 - d_zt)
    ups = float((2.0 / k) * (w2 @ p_off_sq @ w2))
    f_jk = float((x_t @ p_breve @ x_t) / np.sqrt(k * ups))

    b0 = 1.25
    e0 = y_t - b0 * x_t
    me0 = m_zt @ e0
    w_b0 = e0 * me0 / (1.0 - d_zt)
    q_b0 = float((e0 @ p_breve @ e0) / np.sqrt(k))
    phi_b0 = float((2.0 / k) * (w_b0 @ p_off_sq @ w_b0))

    return {
        "jive1": b_j1,
        "jive2": b_j2,
        "ijive": b_ij,
        "ujive": b_u,
        "hlim": b_hlim,
        "hful": b_hful,
        "se_hful": se_hful,
        "f_jk": f_jk,
        "upsilon": ups,
        "q_b0": q_b0,
        "phi_b0": phi_b0,
    }


def test_exact_nxn_textbook_parity_python_and_rust() -> None:
    rng = np.random.default_rng(20261230)
    n, k, l = 140, 18, 7
    z = rng.standard_normal((n, k))
    w = np.column_stack([np.ones(n), rng.standard_normal((n, l - 1))])
    u = rng.standard_normal(n)
    het = np.sqrt(0.5 + np.abs(z[:, 0]))
    v = het * (0.7 * u + 0.7 * rng.standard_normal(n))
    eps = het * (0.8 * u + 0.6 * rng.standard_normal(n))
    pi = np.linspace(0.1, 0.25, k) / np.sqrt(k / 5.0)
    gamma_w = np.linspace(-1.0, 2.0, l)
    x = z @ pi + w @ (0.4 * gamma_w) + v
    y = 1.75 * x + w @ gamma_w + eps

    oracle = _explicit_nxn_oracle(y, x, z, w, fuller_c=1.0)
    fit_np = fit_manyiv(y, x, z, w=w, fuller_c=1.0, backend="numpy")
    fit_rs = fit_manyiv(y, x, z, w=w, fuller_c=1.0, backend="rust")

    for name, fit in (("numpy", fit_np), ("rust", fit_rs)):
        assert abs(fit.jive1.beta - oracle["jive1"]) < 1e-11, f"{name} jive1"
        assert abs(fit.jive2.beta - oracle["jive2"]) < 1e-11, f"{name} jive2"
        assert abs(fit.ijive.beta - oracle["ijive"]) < 1e-11, f"{name} ijive"
        assert abs(fit.ujive.beta - oracle["ujive"]) < 1e-11, f"{name} ujive"
        assert abs(fit.hlim.beta - oracle["hlim"]) < 1e-11, f"{name} hlim"
        assert abs(fit.hful.beta - oracle["hful"]) < 1e-11, f"{name} hful"
        assert abs(fit.hful.se - oracle["se_hful"]) < 1e-10, f"{name} se_hful"
        assert abs(fit.f_jk.f_jk - oracle["f_jk"]) < 1e-10, f"{name} f_jk"
        assert abs(fit.f_jk.upsilon_hat - oracle["upsilon"]) < 1e-10, f"{name} upsilon"

        q_eval, phi_eval, _ = fit.ar_jk.evaluate(1.25)
        assert abs(q_eval - oracle["q_b0"]) < 1e-10, f"{name} Q(b0)"
        assert abs(phi_eval - oracle["phi_b0"]) < 1e-10, f"{name} Phi(b0)"

    # Verify exact quartic boundary roots of AR_JK one-sided & two-sided CS
    for cs in (fit_np.ar_jk.cs_one_sided, fit_np.ar_jk.cs_two_sided):
        assert cs.topology == "bounded"
        assert len(cs.intervals) == 1
        lo, hi = cs.intervals[0]
        assert np.isfinite(lo) and np.isfinite(hi)
        _, _, ar_lo = fit_np.ar_jk.evaluate(lo)
        _, _, ar_hi = fit_np.ar_jk.evaluate(hi)
        if cs.one_sided:
            assert abs(ar_lo - cs.critical_value) < 1e-7
            assert abs(ar_hi - cs.critical_value) < 1e-7
        else:
            assert abs(abs(ar_lo) - cs.critical_value) < 1e-7
            assert abs(abs(ar_hi) - cs.critical_value) < 1e-7

    # Exact UJIVE/IJIVE/HFUL invariance to massive W * gamma shift
    y_shifted = y + w @ (5000.0 * gamma_w)
    fit_shift = fit_manyiv(y_shifted, x, z, w=w, include_lasso_ridge=False, backend="numpy")
    assert abs(fit_shift.ujive.beta - fit_np.ujive.beta) < 1e-9
    assert abs(fit_shift.ijive.beta - fit_np.ijive.beta) < 1e-9
    assert abs(fit_shift.hful.beta - fit_np.hful.beta) < 1e-9


def test_weak_and_irrelevant_iv_unbounded_ar_set() -> None:
    """Under pure noise instruments (pi = 0), F_JK < 4.14 and AR_JK CS should be unbounded or cover true beta."""
    rng = np.random.default_rng(12345)
    n, k = 400, 30
    z = rng.standard_normal((n, k))
    u = rng.standard_normal(n)
    x = 0.8 * u + 0.6 * rng.standard_normal(n)  # pi = 0 (completely irrelevant!)
    y = 1.5 * x + 0.8 * u + 0.6 * rng.standard_normal(n)

    fit = fit_manyiv(y, x, z, include_lasso_ridge=False, backend="numpy")
    assert not fit.f_jk.strong_for_jive_wald
    assert abs(fit.f_jk.f_jk) < 3.5
    assert fit.ar_jk.cs_one_sided.topology in ("unbounded_all", "disjoint_unbounded")


def test_many_instruments_heteroskedastic_monte_carlo_unbiasedness() -> None:
    """Under K/N = 0.15 with heteroskedasticity, 2SLS is biased toward OLS while HFUL/UJIVE/JIVE are unbiased."""
    rng = np.random.default_rng(999)
    n, k, l = 300, 45, 20
    true_beta = 1.0
    n_rep = 25
    b_tsls, b_hful, b_ujive, b_ijive = [], [], [], []
    for _ in range(n_rep):
        z = rng.standard_normal((n, k))
        w = rng.standard_normal((n, l))
        u = rng.standard_normal(n)
        het = np.sqrt(0.3 + z[:, 0] ** 2)
        v = het * (0.85 * u + 0.52 * rng.standard_normal(n))
        eps = het * (0.85 * u + 0.52 * rng.standard_normal(n))
        pi = np.full(k, 0.25 / np.sqrt(k)) * 2.5
        x = z @ pi + w @ np.full(l, 0.2) + v
        y = true_beta * x + w @ np.full(l, 0.5) + eps
        fit = fit_manyiv(y, x, z, w=w, include_lasso_ridge=False, backend="numpy")
        b_tsls.append(fit.tsls.beta)
        b_hful.append(fit.hful.beta)
        b_ujive.append(fit.ujive.beta)
        b_ijive.append(fit.ijive.beta)

    bias_tsls = abs(float(np.mean(b_tsls)) - true_beta)
    bias_hful = abs(float(np.mean(b_hful)) - true_beta)
    bias_ujive = abs(float(np.mean(b_ujive)) - true_beta)
    bias_ijive = abs(float(np.mean(b_ijive)) - true_beta)
    assert bias_tsls > 0.10, f"Expected strong 2SLS many-IV bias, got {bias_tsls}"
    assert bias_hful < bias_tsls * 0.4, f"HFUL should dramatically reduce bias: {bias_hful} vs {bias_tsls}"
    assert bias_ujive < bias_tsls * 0.4, f"UJIVE should dramatically reduce bias: {bias_ujive} vs {bias_tsls}"
    assert bias_ijive < bias_tsls * 0.4, f"IJIVE should dramatically reduce bias: {bias_ijive} vs {bias_tsls}"


def test_bcch_lasso_iv_and_ridge_jk_iv_parity_rust_vs_numpy() -> None:
    rng = np.random.default_rng(202655)
    n, k = 300, 40
    z = rng.standard_normal((n, k))
    u = rng.standard_normal(n)
    het = np.sqrt(0.5 + np.abs(z[:, 0]))
    v = het * (0.7 * u + 0.7 * rng.standard_normal(n))
    eps = het * (0.8 * u + 0.6 * rng.standard_normal(n))
    pi = np.zeros(k)
    pi[:3] = [0.7, -0.55, 0.45]
    x = z @ pi + v
    y = 2.0 * x + eps

    fit_np = fit_manyiv(y, x, z, backend="numpy")
    fit_rs = fit_manyiv(y, x, z, backend="rust")

    assert fit_np.lasso_iv is not None and fit_rs.lasso_iv is not None
    assert fit_np.ridge_iv is not None and fit_rs.ridge_iv is not None

    assert fit_np.lasso_iv.selected_indices == fit_rs.lasso_iv.selected_indices
    assert {0, 1, 2}.issubset(set(fit_np.lasso_iv.selected_indices))
    assert abs(fit_np.lasso_iv.beta_post_lasso - fit_rs.lasso_iv.beta_post_lasso) < 1e-8
    assert abs(fit_np.lasso_iv.beta_lasso - fit_rs.lasso_iv.beta_lasso) < 1e-8
    assert abs(fit_np.ridge_iv.beta_ridge_jk - fit_rs.ridge_iv.beta_ridge_jk) < 1e-8
    assert abs(fit_np.ridge_iv.lambda_opt - fit_rs.ridge_iv.lambda_opt) / fit_np.ridge_iv.lambda_opt < 1e-5

    # Also test K > N high-dimensional sparse Lasso-IV directly
    z_hd = rng.standard_normal((180, 250))
    u_hd = rng.standard_normal(180)
    x_hd = 0.8 * z_hd[:, 0] - 0.7 * z_hd[:, 5] + 0.6 * z_hd[:, 12] + 0.7 * u_hd + 0.7 * rng.standard_normal(180)
    y_hd = 1.5 * x_hd + 0.8 * u_hd + 0.6 * rng.standard_normal(180)
    las_hd = bcch_lasso_iv_numpy(y_hd, x_hd, z_hd)
    assert {0, 5, 12}.issubset(set(las_hd.selected_indices))
    assert len(las_hd.selected_indices) <= 10
    assert abs(las_hd.beta_post_lasso - 1.5) < 0.25

    # Verify Ridge LOO-PRESS against explicit brute-force LOO on small N
    z_sm = rng.standard_normal((80, 15))
    x_sm = z_sm @ np.full(15, 0.15) + rng.standard_normal(80)
    y_sm = 1.2 * x_sm + rng.standard_normal(80)
    rid = ridge_jackknife_iv_numpy(y_sm, x_sm, z_sm)
    lam = rid.lambda_opt
    p_lam = z_sm @ sla.inv(z_sm.T @ z_sm + lam * np.eye(15)) @ z_sm.T
    press_bf = float(np.sum(((x_sm - p_lam @ x_sm) / (1.0 - np.diag(p_lam))) ** 2))
    assert abs(press_bf - rid.min_loo_press) / press_bf < 1e-10

"""Complete NumPy/SciPy reference engine & unified Python API for `manyiv-silicon`.

Implements every required Many-Weak-IV estimator without materializing N x N projection matrices:
  - Sparse multi-way HDFE absorption (Jacobi-preconditioned CG) & dense control partialling out
  - OLS, 2SLS (baselines)
  - Angrist-Imbens-Krueger (1999) JIVE1 & JIVE2
  - Ackerberg-Devereux (2009) IJIVE
  - Kolesár (2013) UJIVE (unbiased under many instruments + many covariates/FE)
  - Chao-Swanson-Hausman-Newey-Woutersen (2012) HLIM & HFUL + exact CSHNW many-IV HC SEs
  - Mikusheva & Sun (2022) jackknife pre-test F_JK and exact quartic Jackknife-AR inversion
  - Belloni, Chen, Chernozhukov & Hansen (2012) heteroskedastic Lasso-IV / Post-Lasso-IV
  - LOO-PRESS optimal Jackknife Ridge-IV
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg as sla
from scipy import sparse, stats

from manyiv_silicon.neon_kernel import run_neon_kernel

LEV_EPS = 1e-10
MIKUSHEVA_SUN_FJK_CUTOFF_5PCT = 4.14
MAGIC_EXT = 0x4D414E5949563032
DEFAULT_RUST_CLI = Path(__file__).resolve().parent.parent / "target" / "release" / "manyiv-cli"


@dataclass(frozen=True)
class EstimatorSummary:
    name: str
    beta: float
    se: float
    se_ehw: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    aux_alpha: float | None = None


@dataclass(frozen=True)
class ArSetSummary:
    alpha: float
    one_sided: bool
    critical_value: float
    topology: str
    intervals: list[tuple[float, float]]


@dataclass(frozen=True)
class JackknifeArSummary:
    q_coeffs: tuple[float, float, float]
    phi_coeffs: tuple[float, float, float, float, float]
    cs_one_sided: ArSetSummary
    cs_two_sided: ArSetSummary

    def evaluate(self, beta0: float) -> tuple[float, float, float]:
        q0, q1, q2 = self.q_coeffs
        c0, c1, c2, c3, c4 = self.phi_coeffs
        q = q0 + beta0 * (q1 + beta0 * q2)
        phi = c0 + beta0 * (c1 + beta0 * (c2 + beta0 * (c3 + beta0 * c4)))
        ar = q / np.sqrt(phi) if phi > 0.0 else float("nan")
        return float(q), float(phi), float(ar)


@dataclass(frozen=True)
class FjkSummary:
    f_jk: float
    upsilon_hat: float
    f_classic: float
    p_value_irrelevance: float
    strong_for_jive_wald: bool
    k_eff: int


@dataclass(frozen=True)
class LassoIvSummary:
    beta_post_lasso: float
    se_post_lasso: float
    p_value_post_lasso: float
    beta_lasso: float
    se_lasso: float
    p_value_lasso: float
    selected_indices: list[int]
    lambda_: float
    bcch_iters: int
    f_selected: float
    pi_lasso: np.ndarray


@dataclass(frozen=True)
class RidgeIvSummary:
    beta_ridge_jk: float
    se_ridge_jk: float
    p_value_ridge_jk: float
    beta_ridge_plugin: float
    lambda_opt: float
    effective_df: float
    min_loo_press: float


@dataclass(frozen=True)
class ManyIvFit:
    n: int
    k_eff: int
    absorbed_dof: int
    max_leverage: float
    n_singleton_leverage: int
    ols: EstimatorSummary
    tsls: EstimatorSummary
    jive1: EstimatorSummary
    jive2: EstimatorSummary
    ijive: EstimatorSummary
    ujive: EstimatorSummary
    hlim: EstimatorSummary
    hful: EstimatorSummary
    f_jk: FjkSummary
    ar_jk: JackknifeArSummary
    lasso_iv: LassoIvSummary | None
    ridge_iv: RidgeIvSummary | None
    backend: str
    variance_mode: str = "factorized"


def _make_est(name: str, beta: float, se: float, se_ehw: float, aux_alpha: float | None = None) -> EstimatorSummary:
    t_stat = beta / se if np.isfinite(se) and se > 0 else float("nan")
    p_val = float(2.0 * (stats.norm.sf(abs(t_stat)))) if np.isfinite(t_stat) else float("nan")
    z95 = 1.959963984540054
    return EstimatorSummary(
        name=name,
        beta=float(beta),
        se=float(se),
        se_ehw=float(se_ehw),
        t_stat=float(t_stat),
        p_value=p_val,
        ci_low=float(beta - z95 * se),
        ci_high=float(beta + z95 * se),
        aux_alpha=None if aux_alpha is None else float(aux_alpha),
    )


def _orthonormal_basis(z: np.ndarray, rank_tol: float = 1e-10) -> np.ndarray:
    n, k = z.shape
    if k == 0:
        return np.zeros((n, 0), dtype=np.float64)
    g = z.T @ z
    max_d = float(np.max(np.diag(g)))
    if max_d <= 0.0:
        return np.zeros((n, 0), dtype=np.float64)
    try:
        l_mat = sla.cholesky(g, lower=True, check_finite=False)
        diag_l = np.diag(l_mat)
        if np.min(diag_l) > 0.0 and (np.max(diag_l) / np.min(diag_l)) < 1e6:
            # Solve L * U^T = Z^T  =>  U = (L^{-1} Z^T)^T
            u_t = sla.solve_triangular(l_mat, z.T, lower=True, check_finite=False)
            if np.max(np.abs(u_t @ u_t.T - np.eye(k))) < 1e-10:
                return np.ascontiguousarray(u_t.T)
    except sla.LinAlgError:
        pass
    # Rank-revealing QR fallback
    q, r, _ = sla.qr(z, mode="economic", pivoting=True, check_finite=False)
    diag_r = np.abs(np.diag(r))
    rank = int(np.sum(diag_r > rank_tol * float(diag_r[0])))
    return np.ascontiguousarray(q[:, :rank])


def absorb_hdfe_numpy(
    vectors: list[np.ndarray],
    fe_groups: list[np.ndarray],
    tol: float = 1e-13,
    max_iter: int = 2000,
) -> tuple[list[np.ndarray], int, np.ndarray | None]:
    """Sparse HDFE absorption via exact 1-way demeaning or Jacobi-preconditioned CG."""
    n = len(vectors[0])
    if not fe_groups:
        return [v.copy() for v in vectors], 0, np.zeros(n, dtype=np.float64)

    n_dims = len(fe_groups)
    reidx_groups: list[np.ndarray] = []
    n_levels: list[int] = []
    offsets: list[int] = []
    counts_list: list[np.ndarray] = []
    off = 0
    for g in fe_groups:
        _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        reidx_groups.append(inv.astype(np.int64))
        n_levels.append(len(cnt))
        offsets.append(off)
        counts_list.append(cnt.astype(np.float64))
        off += len(cnt)
    counts = np.concatenate(counts_list)
    total_levels = off

    if n_dims == 1:
        g0 = reidx_groups[0]
        c0 = counts_list[0]
        out = []
        for v in vectors:
            sums = np.bincount(g0, weights=v, minlength=n_levels[0])
            out.append(v - (sums / c0)[g0])
        return out, n_levels[0], 1.0 / c0[g0]

    leverage = None
    # Exact 2-way connected-components DoF
    if n_dims == 2:
        l1, l2 = n_levels
        parent = list(range(l1 + l2))

        def find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        g0, g1 = reidx_groups
        for a, b in zip(g0, g1):
            ra, rb = find(int(a)), find(l1 + int(b))
            if ra != rb:
                parent[ra] = rb
        comps = sum(1 for node in range(l1 + l2) if find(node) == node)
        dof = (l1 + l2) - comps
        # Drop one level per connected component. Solve only for distinct
        # observed pairs, in blocks, without forming D (D'D)^-1 D'.
        rows = np.arange(n)
        d = sparse.csr_matrix(
            (np.ones(2 * n), (np.tile(rows, 2), np.r_[g0, l1 + g1])),
            shape=(n, total_levels),
        )
        d = d[:, np.array(parent) != np.arange(total_levels)]
        solve = sparse.linalg.splu((d.T @ d).tocsc()).solve
        _, idx, back = np.unique(g0 * l2 + g1, return_index=True, return_inverse=True)
        h = np.empty(len(idx))
        for start in range(0, len(idx), 64):
            batch = d[idx[start : start + 64]]
            sol = solve(batch.T.toarray())
            h[start : start + 64] = np.asarray(
                batch.multiply(sol.T).sum(axis=1)
            ).ravel()
        leverage = h[back]
    else:
        dof = total_levels - (n_dims - 1)

    inv_diag = np.where(counts > 0.0, 1.0 / counts, 0.0)

    def apply_dt(v: np.ndarray) -> np.ndarray:
        res = np.zeros(total_levels, dtype=np.float64)
        for d in range(n_dims):
            res[offsets[d] : offsets[d] + n_levels[d]] = np.bincount(
                reidx_groups[d], weights=v, minlength=n_levels[d]
            )
        return res

    def apply_d(alpha: np.ndarray) -> np.ndarray:
        res = np.zeros(n, dtype=np.float64)
        for d in range(n_dims):
            res += alpha[offsets[d] : offsets[d] + n_levels[d]][reidx_groups[d]]
        return res

    out = []
    for v in vectors:
        rhs = apply_dt(v)
        rhs_norm = float(np.linalg.norm(rhs))
        if rhs_norm <= 1e-15:
            out.append(v.copy())
            continue
        alpha = np.zeros(total_levels, dtype=np.float64)
        r = rhs.copy()
        z_pre = inv_diag * r
        p = z_pre.copy()
        rz_old = float(np.dot(r, z_pre))
        target = tol * rhs_norm
        for _ in range(max_iter):
            ap = apply_dt(apply_d(p))
            pap = float(np.dot(p, ap))
            if pap <= 1e-30:
                break
            step = rz_old / pap
            alpha += step * p
            r -= step * ap
            if float(np.linalg.norm(r)) <= target:
                break
            z_pre = inv_diag * r
            rz_new = float(np.dot(r, z_pre))
            p = z_pre + (rz_new / max(rz_old, 1e-300)) * p
            rz_old = rz_new
        if np.linalg.norm(r) > target:
            raise ValueError("FE absorption did not converge")
        out.append(v - apply_d(alpha))
    return out, dof, leverage


def invert_quartic_ar_set(
    q_coeffs: tuple[float, float, float],
    phi_coeffs: tuple[float, float, float, float, float],
    alpha: float = 0.05,
    one_sided: bool = True,
) -> ArSetSummary:
    """Exact degree-4 polynomial inversion of Mikusheva-Sun (2022) Jackknife AR test."""
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be between 0 and 0.5")
    z = float(stats.norm.ppf(1.0 - alpha if one_sided else 1.0 - 0.5 * alpha))
    z2 = z * z
    q0, q1, q2 = q_coeffs
    c0, c1, c2, c3, c4 = phi_coeffs

    # Highest-power first for np.roots: d4 x^4 + d3 x^3 + d2 x^2 + d1 x + d0
    poly_hi = np.array([
        q2 * q2 - z2 * c4,
        2.0 * q1 * q2 - z2 * c3,
        q1 * q1 + 2.0 * q0 * q2 - z2 * c2,
        2.0 * q0 * q1 - z2 * c1,
        q0 * q0 - z2 * c0,
    ], dtype=np.float64)
    phi_hi = np.array([c4, c3, c2, c1, c0], dtype=np.float64)

    def real_roots(p: np.ndarray) -> list[float]:
        scale = float(np.max(np.abs(p)))
        if scale == 0.0:
            return []
        idx = 0
        while idx < len(p) - 1 and p[idx] == 0:
            idx += 1
        p_trim = p[idx:]
        if len(p_trim) <= 1:
            return []
        rts = np.roots(p_trim)
        return [float(r.real) for r in rts if abs(r.imag) < 1e-6 * (1.0 + abs(r.real))]

    bpts = sorted(real_roots(poly_hi) + real_roots(phi_hi))
    dedup: list[float] = []
    for r in bpts:
        if not dedup or abs(r - dedup[-1]) > 1e-12 * (abs(r) + abs(dedup[-1])):
            dedup.append(r)

    def accepts(b: float) -> bool:
        q = q0 + b * (q1 + b * q2)
        phi = c0 + b * (c1 + b * (c2 + b * (c3 + b * c4)))
        if phi <= 0.0:
            return False
        ar = q / np.sqrt(phi)
        return (ar <= z + 1e-12) if one_sided else (abs(ar) <= z + 1e-12)

    intervals: list[tuple[float, float]] = []
    m = len(dedup)
    for seg in range(m + 1):
        if m == 0:
            lo, hi, probe = float("-inf"), float("inf"), 0.0
        elif seg == 0:
            r = dedup[0]
            lo, hi, probe = float("-inf"), r, r - (1.0 + abs(r))
        elif seg == m:
            l_val = dedup[-1]
            lo, hi, probe = l_val, float("inf"), l_val + (1.0 + abs(l_val))
        else:
            l_val, r = dedup[seg - 1], dedup[seg]
            lo, hi, probe = l_val, r, 0.5 * (l_val + r)
        if accepts(probe):
            if intervals and intervals[-1][1] == lo and accepts(lo):
                intervals[-1] = (intervals[-1][0], hi)
            else:
                intervals.append((lo, hi))

    # A repeated critical root may be accepted only at the tangency.
    for r in dedup:
        if accepts(r) and not any(lo <= r <= hi for lo, hi in intervals):
            intervals.append((r, r))
    intervals.sort()
    if not intervals:
        topo = "empty"
    elif len(intervals) == 1 and np.isinf(intervals[0][0]) and np.isinf(intervals[0][1]):
        topo = "unbounded_all"
    elif any(np.isinf(lo) or np.isinf(hi) for lo, hi in intervals):
        topo = "disjoint_unbounded"
    else:
        topo = "bounded"

    return ArSetSummary(
        alpha=alpha,
        one_sided=one_sided,
        critical_value=z,
        topology=topo,
        intervals=intervals,
    )


def _cshnw_se(
    u: np.ndarray,
    p_diag: np.ndarray,
    y_tilde: np.ndarray,
    x_tilde: np.ndarray,
    beta: float,
    denom_h: float,
) -> tuple[float, float]:
    e = y_tilde - beta * x_tilde
    ee = float(np.dot(e, e))
    gamma = float(np.dot(x_tilde, e) / ee) if ee > 1e-30 else 0.0
    x_perp = x_tilde - gamma * e
    px_perp = u @ (u.T @ x_perp)
    jive_xp = px_perp - p_diag * x_perp
    term1 = float(np.sum((jive_xp * e) ** 2))
    w_cross = e * x_perp
    a_mat = u.T @ (w_cross[:, None] * u)
    term2 = float(np.sum(a_mat * a_mat) - np.sum((p_diag * w_cross) ** 2))
    sigma = max(term1 + term2, 0.1 * term1, 0.0)
    se_cshnw = float(np.sqrt(sigma) / abs(denom_h)) if abs(denom_h) > 1e-18 else float("nan")
    se_ehw = float(np.sqrt(term1) / abs(denom_h)) if abs(denom_h) > 1e-18 else float("nan")
    return se_cshnw, se_ehw


def bcch_lasso_iv_numpy(
    y_tilde: np.ndarray,
    x_tilde: np.ndarray,
    z_tilde: np.ndarray,
    c: float = 1.1,
    gamma: float | None = None,
    max_bcch_iter: int = 15,
    max_cd_iter: int = 1000,
    tol: float = 1e-8,
) -> LassoIvSummary:
    """BCCH (2012, Econometrica) heteroskedastic-robust Lasso-IV and Post-Lasso-IV."""
    n, k = z_tilde.shape
    gamma_eff = (0.1 / max(np.log(max(n, k)), 1.0)) if gamma is None else gamma
    p_tail = min(max(1.0 - gamma_eff / (2.0 * max(k, 1)), 0.5 + 1e-6), 1.0 - 1e-15)
    lam = float(2.0 * c * np.sqrt(n) * stats.norm.ppf(p_tail))

    z_sq = np.sum(z_tilde * z_tilde, axis=0)
    x_mean = float(np.mean(x_tilde))
    resid = x_tilde - x_mean
    pi = np.zeros(k, dtype=np.float64)
    prev_sup: list[int] = []
    bcch_iters = 0
    inv_n = 1.0 / n

    for it in range(1, max_bcch_iter + 1):
        bcch_iters = it
        psi = np.maximum(np.sqrt(np.mean((z_tilde * resid[:, None]) ** 2, axis=0)), 1e-12)
        r = x_tilde - z_tilde @ pi
        active = pi != 0.0
        for outer in range(max_cd_iter):
            full_sweep = (outer == 0) or (outer % 10 == 0)
            max_diff = 0.0
            for j in range(k):
                if not full_sweep and not active[j]:
                    continue
                zsq_j = z_sq[j]
                if zsq_j <= 1e-18:
                    continue
                zj = z_tilde[:, j]
                old = pi[j]
                rho = float(np.dot(zj, r)) * inv_n + old * (zsq_j * inv_n)
                thresh = 0.5 * lam * inv_n * psi[j]
                if rho > thresh:
                    new_v = (rho - thresh) / (zsq_j * inv_n)
                elif rho < -thresh:
                    new_v = (rho + thresh) / (zsq_j * inv_n)
                else:
                    new_v = 0.0
                diff = new_v - old
                if diff != 0.0:
                    pi[j] = new_v
                    r -= diff * zj
                    if new_v != 0.0:
                        active[j] = True
                    if abs(diff) > max_diff:
                        max_diff = abs(diff)
            if max_diff < tol:
                if full_sweep:
                    break
                inactive_idx = np.where((~active) & (z_sq > 1e-18))[0]
                if len(inactive_idx) > 0:
                    grads = np.abs(z_tilde[:, inactive_idx].T @ r) * inv_n
                    viol = grads > (0.5 * lam * inv_n * psi[inactive_idx] + tol)
                    if np.any(viol):
                        active[inactive_idx[viol]] = True
                        continue
                break

        sup = [int(j) for j in np.where(np.abs(pi) > 1e-12)[0]]
        if not sup:
            resid = x_tilde - x_mean
        else:
            u_sel = _orthonormal_basis(z_tilde[:, sup])
            resid = x_tilde - u_sel @ (u_sel.T @ x_tilde)
        if it > 1 and sup == prev_sup:
            break
        prev_sup = sup

    sel = [int(j) for j in np.where(np.abs(pi) > 1e-12)[0]]

    def iv_from_d(d: np.ndarray) -> tuple[float, float, float]:
        den = float(np.dot(d, x_tilde))
        if abs(den) <= 1e-18:
            return float("nan"), float("nan"), float("nan")
        beta = float(np.dot(d, y_tilde) / den)
        e = y_tilde - beta * x_tilde
        se = float(np.sqrt(np.sum((d * e) ** 2)) / abs(den))
        pv = float(2.0 * (1.0 - stats.norm.cdf(abs(beta / se)))) if se > 0 else float("nan")
        return beta, se, pv

    d_lasso = z_tilde @ pi
    b_l, se_l, pv_l = iv_from_d(d_lasso)

    if not sel:
        b_p, se_p, pv_p, f_sel = float("nan"), float("nan"), float("nan"), 0.0
    else:
        u_sel = _orthonormal_basis(z_tilde[:, sel])
        s_rank = u_sel.shape[1]
        c_sel = u_sel.T @ x_tilde
        d_post = u_sel @ c_sel
        xpx = float(np.dot(c_sel, c_sel))
        xmx = max(float(np.dot(x_tilde, x_tilde)) - xpx, 1e-30)
        f_sel = (xpx / s_rank) / (xmx / max(n - s_rank, 1)) if s_rank > 0 else 0.0
        b_p, se_p, pv_p = iv_from_d(d_post)

    return LassoIvSummary(
        beta_post_lasso=b_p,
        se_post_lasso=se_p,
        p_value_post_lasso=pv_p,
        beta_lasso=b_l,
        se_lasso=se_l,
        p_value_lasso=pv_l,
        selected_indices=sel,
        lambda_=lam,
        bcch_iters=bcch_iters,
        f_selected=float(f_sel),
        pi_lasso=pi,
    )


def ridge_jackknife_iv_numpy(
    y_tilde: np.ndarray,
    x_tilde: np.ndarray,
    z_tilde: np.ndarray,
) -> RidgeIvSummary:
    """LOO-PRESS optimal Jackknife Ridge-IV using O(K^3) eigendecomposition (zero N x N matrices)."""
    n, _k = z_tilde.shape
    g = z_tilde.T @ z_tilde
    evals, evecs = sla.eigh(g, check_finite=False)
    evals = np.maximum(evals, 0.0)
    w_rot = z_tilde @ evecs
    w_rot_sq = w_rot * w_rot
    rhs_rot = w_rot.T @ x_tilde
    max_ev = max(float(np.max(evals)), 1e-12)

    def eval_press(lam: float) -> float:
        inv = 1.0 / (evals + lam)
        p_diag = w_rot_sq @ inv
        px = w_rot @ (rhs_rot * inv)
        denom = np.maximum(1.0 - p_diag, 1e-6)
        r = (x_tilde - px) / denom
        return float(np.dot(r, r))

    grid = np.geomspace(1e-5 * max_ev, 1e3 * max_ev, 40)
    presses = [eval_press(float(lam)) for lam in grid]
    best_i = int(np.argmin(presses))
    best_lam = float(grid[best_i])
    best_press = presses[best_i]

    # Golden-section refinement in log-lambda
    a = float(np.log(grid[max(best_i - 1, 0)]))
    b = float(np.log(grid[min(best_i + 1, len(grid) - 1)]))
    phi = 0.6180339887498949
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = eval_press(float(np.exp(c))), eval_press(float(np.exp(d)))
    for _ in range(14):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = eval_press(float(np.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = eval_press(float(np.exp(d)))
    ref_lam = float(np.exp(0.5 * (a + b)))
    ref_press = eval_press(ref_lam)
    if ref_press < best_press:
        best_lam, best_press = ref_lam, ref_press

    inv = 1.0 / (evals + best_lam)
    p_diag = w_rot_sq @ inv
    px = w_rot @ (rhs_rot * inv)
    eff_df = float(np.sum(evals * inv))

    valid = (1.0 - p_diag) > LEV_EPS
    x_jk = np.where(valid, (px - p_diag * x_tilde) / np.where(valid, 1.0 - p_diag, 1.0), 0.0)
    den_jk = float(np.dot(x_jk, x_tilde))
    b_jk = float(np.dot(x_jk, y_tilde) / den_jk)
    e_jk = y_tilde - b_jk * x_tilde
    se_jk = float(np.sqrt(np.sum((x_jk * e_jk) ** 2)) / abs(den_jk))
    pv_jk = float(2.0 * (1.0 - stats.norm.cdf(abs(b_jk / se_jk)))) if se_jk > 0 else float("nan")
    b_plug = float(np.dot(px, y_tilde) / np.dot(px, x_tilde))

    return RidgeIvSummary(
        beta_ridge_jk=b_jk,
        se_ridge_jk=se_jk,
        p_value_ridge_jk=pv_jk,
        beta_ridge_plugin=b_plug,
        lambda_opt=best_lam,
        effective_df=eff_df,
        min_loo_press=best_press,
    )


def _pairwise_moments(u, h, weights):
    """Exact off-diagonal MS weights with a bounded lower-triangular sweep."""
    if np.any(1 - h <= LEV_EPS):
        raise ValueError("Exact cross-fit requires leverage strictly below one")
    total = np.zeros((3, 3))
    block = min(512, (len(h) + 1) // 2)
    for i in range(0, len(h), block):
        a = slice(i, i + block)
        for j in range(0, i + 1, block):
            b = slice(j, j + block)
            p2 = np.square(u[a] @ u[b].T)
            denom = (1 - h[a, None]) * (1 - h[None, b]) + p2
            p2 /= denom
            if i == j:
                np.fill_diagonal(p2, 0)
            part = weights[a].T @ (p2 @ weights[b])
            total += part if i == j else part + part.T
    return total


def fit_manyiv(
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    w: np.ndarray | None = None,
    fe_groups: list[np.ndarray] | None = None,
    fuller_c: float = 1.0,
    alpha: float = 0.05,
    include_lasso_ridge: bool = True,
    backend: str = "numpy",
    variance_mode: str = "factorized",
) -> ManyIvFit:
    """Fit full Many-Weak-IV suite (OLS, 2SLS, JIVE1/2, IJIVE, UJIVE, HLIM, HFUL, F_JK, AR_JK, Lasso-IV, Ridge-IV).

    Parameters
    ----------
    backend : {"numpy", "neon", "rust"}
        - "numpy": pure NumPy/SciPy zero-(N x N) reference implementation.
        - "neon": dispatches the core partialled-out kernel to the standalone Apple Silicon
          ARM64+NEON Mach-O executable (`manyiv_neon_kernel`).
        - "rust": dispatches the full pipeline (up to two FE dimensions) to
          the compiled zero-dependency Rust binary (`manyiv-cli`).
    variance_mode : {"factorized", "exact"}
        The exact NumPy mode retains the pair-specific denominator.
    """
    if backend not in {"numpy", "rust", "neon"} or variance_mode not in {
        "factorized",
        "exact",
    }:
        raise ValueError("Unknown backend or variance mode")
    if variance_mode == "exact" and backend != "numpy":
        raise ValueError("Exact pairwise variance requires backend=numpy")
    if not (0 < alpha < 0.5 and np.isfinite(fuller_c) and fuller_c >= 0):
        raise ValueError(
            "Require 0 < alpha < 0.5 and finite nonnegative Fuller adjustment"
        )
    y_raw = np.asarray(y, dtype=np.float64).ravel()
    x_raw = np.asarray(x, dtype=np.float64).ravel()
    z_raw = np.asarray(z, dtype=np.float64)
    if z_raw.ndim == 1:
        z_raw = z_raw[:, None]
    n, k = z_raw.shape
    w_raw = None if w is None else np.asarray(w, dtype=np.float64)
    if w_raw is not None and w_raw.ndim not in (1, 2):
        raise ValueError("Controls must be a vector or matrix")
    if w_raw is not None and w_raw.ndim == 1:
        w_raw = w_raw[:, None]
    fe_list = []
    for group in [] if fe_groups is None else fe_groups:
        g = np.asarray(group)
        if g.ndim != 1 or (g.dtype.kind in "fc" and not np.isfinite(g).all()):
            raise ValueError("Require complete one-dimensional FE labels")
        fe_list.append(np.unique(g, return_inverse=True)[1])

    arrays = [y_raw, x_raw, z_raw, *fe_list] + ([] if w_raw is None else [w_raw])
    if any(len(v) != n or not np.isfinite(v).all() for v in arrays):
        raise ValueError("Require finite inputs with identical row counts")
    if not 0 < k < n or n < 3 or (w_raw is not None and w_raw.shape[1] >= n):
        raise ValueError(
            "Require N >= 3 and 0 < K < N. For wide designs use bcch_lasso_iv_numpy directly"
        )
    if len(fe_list) > 2:
        raise ValueError("Full jackknife fit supports at most two FE dimensions")
    if backend == "rust":
        try:
            fit = _fit_via_rust_cli(
                y_raw, x_raw, z_raw, w_raw, fe_list, fuller_c=fuller_c, alpha=alpha
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError("Rust fit failed. Check rank and FE convergence") from exc
        if (
            fit.k_eff == 0
            or n <= fit.absorbed_dof + fit.k_eff
            or not np.isfinite([fit.tsls.beta, fit.hlim.beta]).all()
        ):
            raise ValueError("Degenerate first stage or saturated design")
        return (
            fit if include_lasso_ridge else replace(fit, lasso_iv=None, ridge_iv=None)
        )

    # Step 1: Sparse HDFE absorption + dense control partialling out
    cols = [y_raw, x_raw] + [z_raw[:, j] for j in range(k)]
    if w_raw is not None:
        cols += [w_raw[:, j] for j in range(w_raw.shape[1])]
    absorbed, dof, p_w_diag = absorb_hdfe_numpy(cols, fe_list)
    y_tilde = absorbed[0]
    x_tilde = absorbed[1]
    z_tilde = np.column_stack(absorbed[2 : 2 + k]) if k > 0 else np.zeros((n, 0))
    p_w_y = y_raw - y_tilde
    p_w_x = x_raw - x_tilde

    if w_raw is not None and w_raw.shape[1] > 0:
        w_tilde = np.column_stack(absorbed[2 + k :])
        w_tilde[
            :, np.linalg.norm(w_tilde, axis=0) <= 1e-12 * np.linalg.norm(w_raw, axis=0)
        ] = 0
        qw = _orthonormal_basis(w_tilde)
        dof += qw.shape[1]
        py_w = qw @ (qw.T @ y_tilde)
        px_w = qw @ (qw.T @ x_tilde)
        y_tilde = y_tilde - py_w
        x_tilde = x_tilde - px_w
        z_tilde = z_tilde - qw @ (qw.T @ z_tilde)
        p_w_y = p_w_y + py_w
        p_w_x = p_w_x + px_w
        if p_w_diag is not None:
            p_w_diag = p_w_diag + np.sum(qw * qw, axis=1)

    # Drop projection roundoff on fully absorbed columns before rank detection.
    if dof:
        z_tilde[
            :, np.linalg.norm(z_tilde, axis=0) <= 1e-12 * np.linalg.norm(z_raw, axis=0)
        ] = 0
    u = _orthonormal_basis(z_tilde)
    k_eff = u.shape[1]
    if not k_eff or k_eff + dof >= n:
        raise ValueError("No excluded variation or saturated first stage")
    if np.linalg.norm(u.T @ x_tilde) <= 1e-13 * np.linalg.norm(x_raw):
        raise ValueError("No identified first stage")
    if np.linalg.matrix_rank(np.column_stack([y_tilde, x_tilde])) < 2:
        raise ValueError("Collinear outcome and treatment after absorption")
    if (
        backend == "neon"
        and w_raw is None
        and not fe_list
        and k_eff == k
        and np.max(np.sum(u * u, axis=1)) < 1 - LEV_EPS
        and np.linalg.cond(z_tilde) < 1e5
    ):
        nk = run_neon_kernel(y_tilde, x_tilde, z_tilde, fuller_c=fuller_c)
        p_diag = np.sum(u * u, axis=1)
        px = u @ (u.T @ x_tilde)
        se_ols = float(np.sqrt(np.sum((x_tilde * (y_tilde - nk.ols * x_tilde)) ** 2)) / abs(np.dot(x_tilde, x_tilde)))
        se_tsls = float(np.sqrt(np.sum((px * (y_tilde - nk.tsls * x_tilde)) ** 2)) / abs(np.dot(px, x_tilde)))
        se_ols *= np.sqrt(n/(n-1))
        se_tsls *= np.sqrt(n/(n-1))
        m_ok = (1.0 - p_diag) > LEV_EPS
        x_j1 = np.where(m_ok, (px - p_diag * x_tilde) / np.where(m_ok, 1.0 - p_diag, 1.0), 0.0)
        se_j1, _ = _cshnw_se(u, p_diag, y_tilde, x_tilde, nk.jive1, float(np.dot(x_j1, x_tilde)))
        se_j2, _ = _cshnw_se(u, p_diag, y_tilde, x_tilde, nk.jive2, nk.q_xx)
        f_classic = float(np.dot(px, x_tilde) / k_eff) / max(float(np.dot(x_tilde, x_tilde) - np.dot(px, x_tilde)) / max(n - k_eff, 1), 1e-30)
        fjk = FjkSummary(
            f_jk=nk.f_jk,
            upsilon_hat=nk.upsilon_hat,
            f_classic=f_classic,
            p_value_irrelevance=float(1.0 - stats.norm.cdf(nk.f_jk)),
            strong_for_jive_wald=bool(nk.f_jk > MIKUSHEVA_SUN_FJK_CUTOFF_5PCT),
            k_eff=k_eff,
        )
        ar = JackknifeArSummary(
            q_coeffs=nk.q_coeffs,
            phi_coeffs=nk.phi_coeffs,
            cs_one_sided=invert_quartic_ar_set(nk.q_coeffs, nk.phi_coeffs, alpha=alpha, one_sided=True),
            cs_two_sided=invert_quartic_ar_set(nk.q_coeffs, nk.phi_coeffs, alpha=alpha, one_sided=False),
        )
        lasso_res = bcch_lasso_iv_numpy(y_tilde, x_tilde, z_tilde) if include_lasso_ridge else None
        ridge_res = ridge_jackknife_iv_numpy(y_tilde, x_tilde, z_tilde) if include_lasso_ridge else None
        se_j1_ehw = np.linalg.norm(x_j1*(y_tilde-nk.jive1*x_tilde))/abs(x_j1@x_tilde)
        se_j2_ehw = np.linalg.norm((px-p_diag*x_tilde)*(y_tilde-nk.jive2*x_tilde))/abs(nk.q_xx)
        j1_est = _make_est("JIVE1", nk.jive1, se_j1, se_j1_ehw)
        # UJIVE instruments y as well as x, so the asymmetric LOO operator
        # must act on y before the outer product with x.
        y_loo = (u@(u.T@y_tilde)-p_diag*y_tilde)/(1-p_diag)
        b_u = (x_tilde@y_loo)/(x_j1@x_tilde)
        se_u,_ = _cshnw_se(u,p_diag,y_tilde,x_tilde,b_u,x_j1@x_tilde)
        ehw_u = np.linalg.norm(x_j1*(y_tilde-b_u*x_tilde))/abs(x_j1@x_tilde)
        return ManyIvFit(
            n=n,
            k_eff=k_eff,
            absorbed_dof=0,
            max_leverage=nk.max_leverage,
            n_singleton_leverage=int(np.sum(~m_ok)),
            ols=_make_est("OLS", nk.ols, se_ols, se_ols),
            tsls=_make_est("2SLS", nk.tsls, se_tsls, se_tsls),
            jive1=j1_est,
            jive2=_make_est("JIVE2", nk.jive2, se_j2, se_j2_ehw),
            ijive=_make_est("IJIVE", nk.jive1, se_j1, se_j1_ehw),
            ujive=_make_est("UJIVE", b_u, se_u, ehw_u),
            hlim=_make_est("HLIM", nk.hlim, nk.se_hlim, nk.se_hlim, nk.alpha_hlim),
            hful=_make_est("HFUL", nk.hful, nk.se_hful, nk.se_hful, nk.alpha_hful),
            f_jk=fjk,
            ar_jk=ar,
            lasso_iv=lasso_res,
            ridge_iv=ridge_res,
            backend="neon",
        )

    # Pure NumPy/SciPy zero-(N x N) reference path
    cy = u.T @ y_tilde
    cx = u.T @ x_tilde
    p_diag = np.sum(u * u, axis=1)
    py = u @ cy
    px = u @ cx
    yy = float(np.dot(y_tilde, y_tilde))
    xy = float(np.dot(x_tilde, y_tilde))
    xx = float(np.dot(x_tilde, x_tilde))
    q_yy = float(np.dot(cy, cy) - np.sum(p_diag * y_tilde * y_tilde))
    q_xy = float(np.dot(cx, cy) - np.sum(p_diag * x_tilde * y_tilde))
    q_xx = float(np.dot(cx, cx) - np.sum(p_diag * x_tilde * x_tilde))
    m_ok = (1.0 - p_diag) > LEV_EPS
    df_adj = n / max(n - dof - 1, 1)

    # OLS & 2SLS
    b_ols = xy / xx
    se_ols = float(np.sqrt(df_adj * np.sum((x_tilde * (y_tilde - b_ols * x_tilde)) ** 2)) / abs(xx))
    ols = _make_est("OLS", b_ols, se_ols, se_ols)

    cx2 = float(np.dot(cx, cx))
    b_tsls = float(np.dot(cx, cy) / cx2)
    se_tsls = float(np.sqrt(df_adj * np.sum((px * (y_tilde - b_tsls * x_tilde)) ** 2)) / abs(cx2))
    tsls = _make_est("2SLS", b_tsls, se_tsls, se_tsls)

    # JIVE1 & JIVE2
    if p_w_diag is not None:
        p_zw_d = p_w_diag + p_diag
        p_zw_x = p_w_x + px
        ok_zw = (1.0 - p_zw_d) > LEV_EPS
        x_j1 = np.where(ok_zw, (p_zw_x - p_zw_d * x_raw) / np.where(ok_zw, 1.0 - p_zw_d, 1.0), 0.0)
        x_j2 = (p_zw_x - p_zw_d * x_raw) / (1.0 - 1.0 / n)
    else:
        x_j1 = np.where(m_ok, (px - p_diag * x_tilde) / np.where(m_ok, 1.0 - p_diag, 1.0), 0.0)
        x_j2 = (px - p_diag * x_tilde) / (1.0 - 1.0 / n)

    den_j1 = float(np.dot(x_j1, x_tilde))
    b_j1 = float(np.dot(x_j1, y_tilde) / den_j1)
    se_j1_ehw = float(np.sqrt(np.sum((x_j1 * (y_tilde - b_j1 * x_tilde)) ** 2)) / abs(den_j1))
    se_j1, _ = _cshnw_se(u, p_diag, y_tilde, x_tilde, b_j1, den_j1)
    jive1 = _make_est("JIVE1", b_j1, se_j1, se_j1_ehw)

    den_j2 = float(np.dot(x_j2, x_tilde))
    b_j2 = float(np.dot(x_j2, y_tilde) / den_j2)
    se_j2_ehw = float(np.sqrt(np.sum((x_j2 * (y_tilde - b_j2 * x_tilde)) ** 2)) / abs(den_j2))
    se_j2, _ = _cshnw_se(u, p_diag, y_tilde, x_tilde, b_j2, q_xx)
    jive2 = _make_est("JIVE2", b_j2, se_j2, se_j2_ehw)

    # IJIVE
    x_ij = np.where(m_ok, (px - p_diag * x_tilde) / np.where(m_ok, 1.0 - p_diag, 1.0), 0.0)
    den_ij = float(np.dot(x_ij, x_tilde))
    b_ij = float(np.dot(x_ij, y_tilde) / den_ij)
    se_ij_ehw = float(np.sqrt(np.sum((x_ij * (y_tilde - b_ij * x_tilde)) ** 2)) / abs(den_ij))
    se_ij, _ = _cshnw_se(u, p_diag, y_tilde, x_tilde, b_ij, den_ij)
    ijive = _make_est("IJIVE", b_ij, se_ij, se_ij_ehw)

    # UJIVE (Kolesár 2013)
    if p_w_diag is not None:
        p_zw_d = p_w_diag + p_diag
        p_zw_y = p_w_y + py
        p_zw_x = p_w_x + px
        ok_u = ((1.0 - p_zw_d) > LEV_EPS) & ((1.0 - p_w_diag) > LEV_EPS)
        d_zw = np.where(ok_u, 1.0 - p_zw_d, 1.0)
        d_w = np.where(ok_u, 1.0 - p_w_diag, 1.0)
        y_u = np.where(ok_u, (p_zw_y - p_zw_d * y_raw) / d_zw - (p_w_y - p_w_diag * y_raw) / d_w, 0.0)
        x_u = np.where(ok_u, (p_zw_x - p_zw_d * x_raw) / d_zw - (p_w_x - p_w_diag * x_raw) / d_w, 0.0)
        den_u = float(np.dot(x_raw, x_u))
        b_u = float(np.dot(x_raw, y_u) / den_u)
        se_u_ehw = float(np.sqrt(np.sum((x_u * (y_tilde - b_u * x_tilde)) ** 2)) / abs(den_u))
        se_u, _ = _cshnw_se(u, p_diag, y_tilde, x_tilde, b_u, den_u)
        ujive = _make_est("UJIVE", b_u, se_u, se_u_ehw)
    else:
        raise ValueError("UJIVE requires control leverages")

    # HLIM & HFUL (CSHNW 2012)
    alpha_tilde = float(sla.eigvalsh([[q_yy,q_xy],[q_xy,q_xx]],[[yy,xy],[xy,xx]])[0])

    h_hlim = q_xx - alpha_tilde * xx
    b_hlim = (q_xy - alpha_tilde * xy) / h_hlim
    se_hlim, se_hlim_ehw = _cshnw_se(u, p_diag, y_tilde, x_tilde, b_hlim, h_hlim)
    hlim = _make_est("HLIM", b_hlim, se_hlim, se_hlim_ehw, alpha_tilde)

    adj = (1.0 - alpha_tilde) * fuller_c / n
    alpha_hat = (alpha_tilde - adj) / (1.0 - adj)
    h_hful = q_xx - alpha_hat * xx
    b_hful = (q_xy - alpha_hat * xy) / h_hful
    se_hful, se_hful_ehw = _cshnw_se(u, p_diag, y_tilde, x_tilde, b_hful, h_hful)
    hful = _make_est("HFUL", b_hful, se_hful, se_hful_ehw, alpha_hat)

    # Mikusheva & Sun (2022) F_JK and exact quartic Jackknife AR
    inv_m = np.where(m_ok, 1.0 / np.where(m_ok, 1.0 - p_diag, 1.0), 0.0)
    my = y_tilde - py
    mx = x_tilde - px
    w0 = y_tilde * my * inv_m
    w1 = (y_tilde * mx + x_tilde * my) * inv_m
    w2 = x_tilde * mx * inv_m

    if variance_mode == "exact":
        weights = np.column_stack([y_tilde*my,y_tilde*mx+x_tilde*my,x_tilde*mx])
        moments = _pairwise_moments(u,p_diag,weights)
        s00,s01,s02 = moments[0]
        s11,s12 = moments[1,1:]
        s22 = moments[2,2]
    else:
        a0 = u.T @ (w0[:, None] * u)
        a1 = u.T @ (w1[:, None] * u)
        a2 = u.T @ (w2[:, None] * u)
        p2 = p_diag * p_diag

        s00 = float(np.sum(a0 * a0) - np.sum(p2 * w0 * w0))
        s01 = float(np.sum(a0 * a1) - np.sum(p2 * w0 * w1))
        s11 = float(np.sum(a1 * a1) - np.sum(p2 * w1 * w1))
        s02 = float(np.sum(a0 * a2) - np.sum(p2 * w0 * w2))
        s12 = float(np.sum(a1 * a2) - np.sum(p2 * w1 * w2))
        s22 = float(np.sum(a2 * a2) - np.sum(p2 * w2 * w2))

    scale = 2.0 / k_eff
    phi_coeffs = (
        scale * s00,
        -2.0 * scale * s01,
        scale * (s11 + 2.0 * s02),
        -2.0 * scale * s12,
        scale * s22,
    )
    inv_sqk = 1.0 / np.sqrt(k_eff)
    q_coeffs = (q_yy * inv_sqk, -2.0 * q_xy * inv_sqk, q_xx * inv_sqk)

    ups_hat = phi_coeffs[4]
    f_jk_val = float(q_xx / np.sqrt(k_eff * ups_hat)) if ups_hat > 0 else float("nan")
    f_classic = float((cx2 / k_eff) / (max(xx - cx2, 1e-30) / max(n - k_eff - dof, 1)))
    fjk = FjkSummary(
        f_jk=f_jk_val,
        upsilon_hat=ups_hat,
        f_classic=f_classic,
        p_value_irrelevance=float(1.0 - stats.norm.cdf(f_jk_val)) if np.isfinite(f_jk_val) else float("nan"),
        strong_for_jive_wald=bool(np.isfinite(f_jk_val) and f_jk_val > MIKUSHEVA_SUN_FJK_CUTOFF_5PCT),
        k_eff=k_eff,
    )
    ar = JackknifeArSummary(
        q_coeffs=q_coeffs,
        phi_coeffs=phi_coeffs,
        cs_one_sided=invert_quartic_ar_set(q_coeffs, phi_coeffs, alpha=alpha, one_sided=True),
        cs_two_sided=invert_quartic_ar_set(q_coeffs, phi_coeffs, alpha=alpha, one_sided=False),
    )

    lasso_res = bcch_lasso_iv_numpy(y_tilde, x_tilde, z_tilde) if include_lasso_ridge else None
    ridge_res = ridge_jackknife_iv_numpy(y_tilde, x_tilde, z_tilde) if include_lasso_ridge else None

    return ManyIvFit(
        n=n,
        k_eff=k_eff,
        absorbed_dof=dof,
        max_leverage=float(np.max(p_diag)),
        n_singleton_leverage=int(np.sum(~m_ok)),
        ols=ols,
        tsls=tsls,
        jive1=jive1,
        jive2=jive2,
        ijive=ijive,
        ujive=ujive,
        hlim=hlim,
        hful=hful,
        f_jk=fjk,
        ar_jk=ar,
        lasso_iv=lasso_res,
        ridge_iv=ridge_res,
        backend="numpy",
        variance_mode=variance_mode,
    )


def _parse_json_float(v: Any) -> float:
    if v is None:
        return float("nan")
    if isinstance(v, str):
        return float(v)
    return float(v)


def _fit_via_rust_cli(
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    w: np.ndarray | None,
    fe_groups: list[np.ndarray],
    fuller_c: float,
    alpha: float,
) -> ManyIvFit:
    n, k = z.shape
    l_cols = 0 if w is None else w.shape[1]
    n_fe = len(fe_groups)
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "ext.bin")
        hdr = struct.pack("<QQQQQddQ", MAGIC_EXT, n, k, l_cols, n_fe, fuller_c, alpha, 0)
        with open(in_p, "wb") as f:
            f.write(hdr)
            f.write(np.ascontiguousarray(y, dtype="<f8").tobytes())
            f.write(np.ascontiguousarray(x, dtype="<f8").tobytes())
            f.write(np.ascontiguousarray(z.T, dtype="<f8").tobytes())
            if w is not None and l_cols > 0:
                f.write(np.ascontiguousarray(w.T, dtype="<f8").tobytes())
            for g in fe_groups:
                f.write(np.ascontiguousarray(g, dtype="<u8").tobytes())
        out = subprocess.check_output([str(DEFAULT_RUST_CLI), "full-json", in_p], text=True)
    d = json.loads(out)

    def est(key: str, label: str) -> EstimatorSummary:
        e = d[key]
        return _make_est(
            label,
            _parse_json_float(e["beta"]),
            _parse_json_float(e["se"]),
            _parse_json_float(e.get("se_ehw", e["se"])),
            None if "alpha" not in e else _parse_json_float(e["alpha"]),
        )

    def parse_ivs(ivs: list[list[Any]]) -> list[tuple[float, float]]:
        return [(_parse_json_float(a), _parse_json_float(b)) for a, b in ivs]

    ar_d = d["ar_jk"]
    q_c = tuple(_parse_json_float(v) for v in ar_d["q_coeffs"])
    p_c = tuple(_parse_json_float(v) for v in ar_d["phi_coeffs"])
    fjk_d = d["f_jk"]
    fjk_v = _parse_json_float(fjk_d["f_jk"])
    las_d = d["lasso_iv"]
    rid_d = d["ridge_iv"]

    return ManyIvFit(
        n=int(d["n"]),
        k_eff=int(d["k_eff"]),
        absorbed_dof=int(d["absorbed_dof"]),
        max_leverage=_parse_json_float(d["max_leverage"]),
        n_singleton_leverage=int(d["n_singleton_leverage"]),
        ols=est("ols", "OLS"),
        tsls=est("tsls", "2SLS"),
        jive1=est("jive1", "JIVE1"),
        jive2=est("jive2", "JIVE2"),
        ijive=est("ijive", "IJIVE"),
        ujive=est("ujive", "UJIVE"),
        hlim=est("hlim", "HLIM"),
        hful=est("hful", "HFUL"),
        f_jk=FjkSummary(
            f_jk=fjk_v,
            upsilon_hat=_parse_json_float(fjk_d["upsilon_hat"]),
            f_classic=_parse_json_float(fjk_d["f_classic"]),
            p_value_irrelevance=float(1.0 - stats.norm.cdf(fjk_v)) if np.isfinite(fjk_v) else float("nan"),
            strong_for_jive_wald=bool(fjk_d["strong_for_jive_wald"]),
            k_eff=int(d["k_eff"]),
        ),
        ar_jk=JackknifeArSummary(
            q_coeffs=q_c,  # type: ignore[arg-type]
            phi_coeffs=p_c,  # type: ignore[arg-type]
            cs_one_sided=ArSetSummary(
                alpha=alpha,
                one_sided=True,
                critical_value=float(stats.norm.ppf(1.0 - alpha)),
                topology=ar_d["one_sided_topology"],
                intervals=parse_ivs(ar_d["one_sided_intervals"]),
            ),
            cs_two_sided=ArSetSummary(
                alpha=alpha,
                one_sided=False,
                critical_value=float(stats.norm.ppf(1.0 - 0.5 * alpha)),
                topology=ar_d["two_sided_topology"],
                intervals=parse_ivs(ar_d["two_sided_intervals"]),
            ),
        ),
        lasso_iv=LassoIvSummary(
            beta_post_lasso=_parse_json_float(las_d["beta_post_lasso"]),
            se_post_lasso=_parse_json_float(las_d["se_post_lasso"]),
            p_value_post_lasso=_parse_json_float(las_d["p_value_post_lasso"]),
            beta_lasso=_parse_json_float(las_d["beta_lasso"]),
            se_lasso=_parse_json_float(las_d["se_lasso"]),
            p_value_lasso=_parse_json_float(las_d["p_value_lasso"]),
            selected_indices=[int(i) for i in las_d["selected_indices"]],
            lambda_=_parse_json_float(las_d["lambda"]),
            bcch_iters=int(las_d["bcch_iters"]),
            f_selected=_parse_json_float(las_d["f_selected"]),
            pi_lasso=np.asarray(las_d["pi_lasso"],dtype=np.float64),
        ),
        ridge_iv=RidgeIvSummary(
            beta_ridge_jk=_parse_json_float(rid_d["beta_ridge_jk"]),
            se_ridge_jk=_parse_json_float(rid_d["se_ridge_jk"]),
            p_value_ridge_jk=_parse_json_float(rid_d["p_value_ridge_jk"]),
            beta_ridge_plugin=_parse_json_float(rid_d["beta_ridge_plugin"]),
            lambda_opt=_parse_json_float(rid_d["lambda_opt"]),
            effective_df=_parse_json_float(rid_d["effective_df"]),
            min_loo_press=_parse_json_float(rid_d["min_loo_press"]),
        ),
        backend="rust",
    )

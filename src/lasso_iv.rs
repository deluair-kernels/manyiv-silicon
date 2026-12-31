//! Belloni, Chen, Chernozhukov & Hansen (2012, Econometrica) Optimal First-Stage IV:
//! - Heteroskedastic-robust data-driven Lasso-IV & Post-Lasso-IV (`bcch_lasso_iv`)
//!   Supports K >> N high-dimensional instruments via active-set cyclic coordinate descent.
//! - LOO-PRESS optimal Jackknife Ridge-IV (`ridge_jackknife_iv`) for dense weak instruments
//!   via O(K^3) spectral decomposition of Z'Z with zero N x N matrix materialization.

use crate::linalg::{
    dot, gram_matrix, normal_cdf, normal_quantile, orthonormal_basis, sym_eigen_jacobi, ColMat,
};

#[derive(Debug, Clone)]
pub struct LassoIvConfig {
    /// BCCH (2012) penalty constant c (default 1.1).
    pub c: f64,
    /// Significance level gamma for penalty (None => BCCH default 0.1 / ln(max(N, K))).
    pub gamma: Option<f64>,
    /// Maximum heteroskedastic loading refinement iterations (default 15).
    pub max_bcch_iter: usize,
    /// Maximum coordinate descent sweeps per BCCH iteration (default 1000).
    pub max_cd_iter: usize,
    /// Coordinate descent convergence tolerance (default 1e-8).
    pub tol: f64,
}

impl Default for LassoIvConfig {
    fn default() -> Self {
        Self {
            c: 1.1,
            gamma: None,
            max_bcch_iter: 15,
            max_cd_iter: 1000,
            tol: 1e-8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LassoIvResult {
    /// Post-Lasso-IV estimate (BCCH 2012 Theorem 2 default; falls back to NaN if support empty).
    pub beta_post_lasso: f64,
    pub se_post_lasso: f64,
    pub p_value_post_lasso: f64,
    /// Plug-in Lasso-IV estimate using Z * pi_hat_lasso directly.
    pub beta_lasso: f64,
    pub se_lasso: f64,
    pub p_value_lasso: f64,
    /// Indices of selected instruments (non-zero Lasso coefficients).
    pub selected_indices: Vec<usize>,
    /// BCCH theoretical penalty level lambda.
    pub lambda: f64,
    /// Number of BCCH loading iterations executed.
    pub bcch_iters: usize,
    /// First-stage F statistic on selected instruments.
    pub f_selected: f64,
    /// Estimated first-stage Lasso coefficient vector (length K).
    pub pi_lasso: Vec<f64>,
}

#[inline]
fn soft_threshold(z: f64, thresh: f64) -> f64 {
    if z > thresh {
        z - thresh
    } else if z < -thresh {
        z + thresh
    } else {
        0.0
    }
}

/// Weighted Lasso via active-set cyclic coordinate descent:
///   min_pi (1 / (2 N)) ||x - Z pi||_2^2 + (lambda / N) sum_j psi_j |pi_j|
fn solve_weighted_lasso(
    z: &ColMat,
    x: &[f64],
    z_sq_norms: &[f64],
    psi: &[f64],
    lambda: f64,
    pi: &mut [f64],
    max_iter: usize,
    tol: f64,
) {
    let n = z.nrows;
    let k = z.ncols;
    let inv_n = 1.0 / (n as f64);

    // Maintain residual r = x - Z pi
    let mut r = x.to_vec();
    for j in 0..k {
        let pj = pi[j];
        if pj != 0.0 {
            let zj = z.col(j);
            for i in 0..n {
                r[i] -= pj * zj[i];
            }
        }
    }

    let mut active: Vec<bool> = (0..k).map(|j| pi[j] != 0.0).collect();

    for outer in 0..max_iter {
        // Full pass every 10th iteration or on iter 0 to check KKT conditions on inactive variables
        let full_sweep = outer == 0 || (outer % 10 == 0);
        let mut max_diff = 0.0_f64;

        for j in 0..k {
            if !full_sweep && !active[j] {
                continue;
            }
            let zj_sq = z_sq_norms[j];
            if zj_sq <= 1e-18 {
                continue;
            }
            let zj = z.col(j);
            let old = pi[j];
            // Partial correlation: (1/N) z_j' (r + old * z_j) = (1/N) z_j' r + old * (zj_sq / N)
            // Note: BCCH (2012) eq. (2.6) defines objective (1/N)||x - Z pi||^2 + (lambda/N) sum psi_j |pi_j|,
            // which is equivalent to (1/(2N))||x - Z pi||^2 + (lambda/(2N)) sum psi_j |pi_j|.
            let rho = dot(zj, &r) * inv_n + old * (zj_sq * inv_n);
            let thresh = (0.5 * lambda * inv_n) * psi[j];
            let new_val = soft_threshold(rho, thresh) / (zj_sq * inv_n);
            let diff = new_val - old;
            if diff != 0.0 {
                pi[j] = new_val;
                for i in 0..n {
                    r[i] -= diff * zj[i];
                }
                if new_val != 0.0 {
                    active[j] = true;
                }
                let ad = diff.abs();
                if ad > max_diff {
                    max_diff = ad;
                }
            }
        }

        if max_diff < tol {
            if full_sweep {
                break;
            }
            // Verify KKT on all coordinates before terminating
            let mut kkt_violated = false;
            for j in 0..k {
                if !active[j] && z_sq_norms[j] > 1e-18 {
                    let grad = dot(z.col(j), &r).abs() * inv_n;
                    if grad > (0.5 * lambda * inv_n) * psi[j] + tol {
                        active[j] = true;
                        kkt_violated = true;
                    }
                }
            }
            if !kkt_violated {
                break;
            }
        }
    }
}

/// Belloni, Chen, Chernozhukov & Hansen (2012, Econometrica) Heteroskedastic Lasso-IV & Post-Lasso-IV.
pub fn bcch_lasso_iv(
    y_tilde: &[f64],
    x_tilde: &[f64],
    z_tilde: &ColMat,
    cfg: &LassoIvConfig,
) -> LassoIvResult {
    let n = y_tilde.len();
    let k = z_tilde.ncols;
    assert_eq!(x_tilde.len(), n);
    assert_eq!(z_tilde.nrows, n);

    let n_f = n as f64;
    let k_f = (k.max(1)) as f64;
    let gamma = cfg
        .gamma
        .unwrap_or_else(|| 0.1 / (n_f.max(k_f).ln().max(1.0)));
    let p_tail = (1.0 - gamma / (2.0 * k_f)).clamp(0.5 + 1e-6, 1.0 - 1e-15);
    let lambda = 2.0 * cfg.c * n_f.sqrt() * normal_quantile(p_tail);

    let z_sq_norms: Vec<f64> = (0..k).map(|j| dot(z_tilde.col(j), z_tilde.col(j))).collect();

    // Initialize BCCH loadings using demeaned x_tilde as initial first-stage residual
    let x_mean = x_tilde.iter().sum::<f64>() / n_f;
    let mut resid: Vec<f64> = x_tilde.iter().map(|&xi| xi - x_mean).collect();
    let mut psi = vec![0.0; k];
    let mut pi = vec![0.0; k];
    let mut prev_support: Vec<usize> = Vec::new();
    let mut bcch_iters = 0usize;

    for it in 1..=cfg.max_bcch_iter {
        bcch_iters = it;
        for j in 0..k {
            let zj = z_tilde.col(j);
            let mut s = 0.0;
            for i in 0..n {
                let t = zj[i] * resid[i];
                s += t * t;
            }
            psi[j] = (s / n_f).sqrt().max(1e-12);
        }

        solve_weighted_lasso(
            z_tilde,
            x_tilde,
            &z_sq_norms,
            &psi,
            lambda,
            &mut pi,
            cfg.max_cd_iter,
            cfg.tol,
        );

        let support: Vec<usize> = (0..k).filter(|&j| pi[j].abs() > 1e-12).collect();

        // Update first-stage residual using Post-Lasso OLS on selected support (BCCH 2012 Algorithm A)
        if support.is_empty() {
            for i in 0..n {
                resid[i] = x_tilde[i] - x_mean;
            }
        } else {
            let mut z_sel = ColMat::zeros(n, support.len());
            for (c_idx, &j) in support.iter().enumerate() {
                z_sel.col_mut(c_idx).copy_from_slice(z_tilde.col(j));
            }
            let u_sel = orthonormal_basis(&z_sel, 1e-10);
            let mut x_hat = vec![0.0; n];
            for j in 0..u_sel.ncols {
                let uj = u_sel.col(j);
                let c = dot(uj, x_tilde);
                for i in 0..n {
                    x_hat[i] += c * uj[i];
                }
            }
            for i in 0..n {
                resid[i] = x_tilde[i] - x_hat[i];
            }
        }

        if it > 1 && support == prev_support {
            break;
        }
        prev_support = support;
    }

    let selected_indices: Vec<usize> = (0..k).filter(|&j| pi[j].abs() > 1e-12).collect();

    // 1. Plug-in Lasso-IV
    let mut d_lasso = vec![0.0; n];
    for &j in &selected_indices {
        let pj = pi[j];
        let zj = z_tilde.col(j);
        for i in 0..n {
            d_lasso[i] += pj * zj[i];
        }
    }
    let (beta_lasso, se_lasso, p_value_lasso) = iv_from_generated_instrument(&d_lasso, y_tilde, x_tilde);

    // 2. Post-Lasso-IV (refit OLS on selected support)
    let (beta_post_lasso, se_post_lasso, p_value_post_lasso, f_selected) =
        if selected_indices.is_empty() {
            (f64::NAN, f64::NAN, f64::NAN, 0.0)
        } else {
            let mut z_sel = ColMat::zeros(n, selected_indices.len());
            for (c_idx, &j) in selected_indices.iter().enumerate() {
                z_sel.col_mut(c_idx).copy_from_slice(z_tilde.col(j));
            }
            let u_sel = orthonormal_basis(&z_sel, 1e-10);
            let s_rank = u_sel.ncols;
            let mut d_post = vec![0.0; n];
            let mut xpx = 0.0;
            for j in 0..s_rank {
                let uj = u_sel.col(j);
                let c = dot(uj, x_tilde);
                xpx += c * c;
                for i in 0..n {
                    d_post[i] += c * uj[i];
                }
            }
            let xx = dot(x_tilde, x_tilde);
            let xmx = (xx - xpx).max(1e-30);
            let f_sel = if s_rank > 0 {
                (xpx / (s_rank as f64)) / (xmx / ((n.saturating_sub(s_rank)).max(1) as f64))
            } else {
                0.0
            };
            let (b, se, pv) = iv_from_generated_instrument(&d_post, y_tilde, x_tilde);
            (b, se, pv, f_sel)
        };

    LassoIvResult {
        beta_post_lasso,
        se_post_lasso,
        p_value_post_lasso,
        beta_lasso,
        se_lasso,
        p_value_lasso,
        selected_indices,
        lambda,
        bcch_iters,
        f_selected,
        pi_lasso: pi,
    }
}

fn iv_from_generated_instrument(d: &[f64], y: &[f64], x: &[f64]) -> (f64, f64, f64) {
    let den = dot(d, x);
    if den.abs() <= 1e-18 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let num = dot(d, y);
    let beta = num / den;
    let mut meat = 0.0;
    for i in 0..y.len() {
        let ei = y[i] - beta * x[i];
        meat += (d[i] * ei).powi(2);
    }
    let se = meat.sqrt() / den.abs();
    let pv = if se > 0.0 && se.is_finite() {
        2.0 * (1.0 - normal_cdf((beta / se).abs()))
    } else {
        f64::NAN
    };
    (beta, se, pv)
}

#[derive(Debug, Clone)]
pub struct RidgeIvResult {
    /// Jackknife Ridge-IV estimate (own-observation bias removed via P_{lambda, ii}).
    pub beta_ridge_jk: f64,
    pub se_ridge_jk: f64,
    pub p_value_ridge_jk: f64,
    /// Plug-in Ridge-IV estimate (for reference).
    pub beta_ridge_plugin: f64,
    /// LOO-PRESS optimal ridge penalty lambda*.
    pub lambda_opt: f64,
    /// Effective degrees of freedom tr(P_lambda) = sum_k d_k / (d_k + lambda*).
    pub effective_df: f64,
    /// Minimum LOO-PRESS objective value.
    pub min_loo_press: f64,
}

/// LOO-PRESS Optimal Jackknife Ridge-IV (Chamberlain-Imbens 2004 / Carrasco 2012 / BCCH 2012 dense complement).
/// Uses O(K^3) spectral decomposition of G = Z'Z to evaluate exact LOO-PRESS across 40 log-spaced lambdas
/// with ZERO N x N matrix materialization.
pub fn ridge_jackknife_iv(y_tilde: &[f64], x_tilde: &[f64], z_tilde: &ColMat) -> RidgeIvResult {
    let n = y_tilde.len();
    let k = z_tilde.ncols;
    assert_eq!(x_tilde.len(), n);
    assert_eq!(z_tilde.nrows, n);

    let g = gram_matrix(z_tilde);
    let (evals, evecs) = sym_eigen_jacobi(&g, k);

    // Compute W = Z * V (N x K, column-major) and ztx_rot = V' Z' x
    let mut w_rot = ColMat::zeros(n, k);
    let mut rhs_rot = vec![0.0; k];
    for m in 0..k {
        let wm = w_rot.col_mut(m);
        for j in 0..k {
            let vjm = evecs.get(j, m);
            if vjm != 0.0 {
                let zj = z_tilde.col(j);
                for i in 0..n {
                    wm[i] += vjm * zj[i];
                }
            }
        }
        rhs_rot[m] = dot(wm, x_tilde);
    }

    // Notice for Ridge projection P_lam = Z (Z'Z + lam I)^{-1} Z' = sum_m (1 / (d_m + lam)) w_m w_m':
    //   P_{lam, ii} = sum_m (1 / (d_m + lam)) w_{im}^2
    //   (P_lam x)_i = sum_m (rhs_rot[m] / (d_m + lam)) w_{im}
    let max_eval = evals.iter().copied().fold(0.0_f64, f64::max).max(1e-12);

    let eval_press = |lam: f64| -> f64 {
        let mut p_diag = vec![0.0; n];
        let mut px = vec![0.0; n];
        for m in 0..k {
            let dm = evals[m].max(0.0);
            let inv = 1.0 / (dm + lam);
            let coef = rhs_rot[m] * inv;
            let wm = w_rot.col(m);
            for i in 0..n {
                let wi = wm[i];
                p_diag[i] += inv * wi * wi;
                px[i] += coef * wi;
            }
        }
        let mut press = 0.0;
        for i in 0..n {
            let denom = (1.0 - p_diag[i]).max(1e-6);
            let r = (x_tilde[i] - px[i]) / denom;
            press += r * r;
        }
        press
    };

    // Log-spaced grid from 1e-5 * max_eval to 1e3 * max_eval
    let log_lo = (1e-5 * max_eval).ln();
    let log_hi = (1e3 * max_eval).ln();
    let n_grid = 40usize;
    let mut best_lam = max_eval;
    let mut best_press = f64::INFINITY;
    let mut best_idx = 0usize;
    let mut grid_lams = Vec::with_capacity(n_grid);
    for g_idx in 0..n_grid {
        let frac = (g_idx as f64) / ((n_grid - 1) as f64);
        let lam = (log_lo + frac * (log_hi - log_lo)).exp();
        grid_lams.push(lam);
        let pr = eval_press(lam);
        if pr < best_press {
            best_press = pr;
            best_lam = lam;
            best_idx = g_idx;
        }
    }

    // Golden-section refinement in log-lambda around best grid point
    let mut a = grid_lams[best_idx.saturating_sub(1)].ln();
    let mut b = grid_lams[(best_idx + 1).min(n_grid - 1)].ln();
    let phi = 0.6180339887498949;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = eval_press(c.exp());
    let mut fd = eval_press(d.exp());
    for _ in 0..14 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = eval_press(c.exp());
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = eval_press(d.exp());
        }
    }
    let refined_lam = (0.5 * (a + b)).exp();
    let refined_press = eval_press(refined_lam);
    if refined_press < best_press {
        best_press = refined_press;
        best_lam = refined_lam;
    }

    // Final P_{lam*, ii} and (P_{lam*} x)_i
    let mut p_diag = vec![0.0; n];
    let mut px = vec![0.0; n];
    let mut effective_df = 0.0;
    for m in 0..k {
        let dm = evals[m].max(0.0);
        let inv = 1.0 / (dm + best_lam);
        effective_df += dm * inv;
        let coef = rhs_rot[m] * inv;
        let wm = w_rot.col(m);
        for i in 0..n {
            let wi = wm[i];
            p_diag[i] += inv * wi * wi;
            px[i] += coef * wi;
        }
    }

    let mut x_jk = vec![0.0; n];
    for i in 0..n {
        let denom = 1.0 - p_diag[i];
        if denom > 1e-10 {
            x_jk[i] = (px[i] - p_diag[i] * x_tilde[i]) / denom;
        }
    }

    let (beta_ridge_jk, se_ridge_jk, p_value_ridge_jk) =
        iv_from_generated_instrument(&x_jk, y_tilde, x_tilde);
    let (beta_ridge_plugin, _, _) = iv_from_generated_instrument(&px, y_tilde, x_tilde);

    RidgeIvResult {
        beta_ridge_jk,
        se_ridge_jk,
        p_value_ridge_jk,
        beta_ridge_plugin,
        lambda_opt: best_lam,
        effective_df,
        min_loo_press: best_press,
    }
}

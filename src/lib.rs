//! `manyiv-silicon` — Many-Weak-Instrument & Heteroskedasticity-Robust IV Econometrics.
//!
//! Avoids N x N projection matrix materialization via O(N K^2) Cholesky/QR orthonormal bases,
//! leverage diagonals P_ii, and exact Frobenius-trace quadratic identities.
//!
//! Implemented methods:
//! - Sparse multi-way HDFE absorption via Jacobi-preconditioned Conjugate Gradient (`hdfe`)
//! - OLS, 2SLS, JIVE1, JIVE2 (Angrist, Imbens & Krueger 1999)
//! - IJIVE (Ackerberg & Devereux 2009)
//! - UJIVE (Kolesár 2013)
//! - HLIM & HFUL + CSHNW many-instrument HC variance (Chao et al. 2012)
//! - Mikusheva & Sun (2022) jackknife pre-test F_JK and exact quartic Jackknife AR inversion
//! - Belloni, Chen, Chernozhukov & Hansen (2012) heteroskedastic Lasso-IV / Post-Lasso-IV
//!   and LOO-PRESS optimal Jackknife Ridge-IV

pub mod estimators;
pub mod hdfe;
pub mod inference;
pub mod lasso_iv;
pub mod linalg;

pub use estimators::{
    fit_all_core, CoreIvSummary, EstimatorResult, HfulConfig, ProjectionBasis,
};
pub use hdfe::{absorb_hdfe, partial_out_controls, HdfeConfig, HdfeResult};
pub use inference::{
    jackknife_ar_inversion, mikusheva_sun_f_jk, ArConfidenceSet, ArInterval, ArTopology,
    FjkResult, JackknifeArResult,
};
pub use lasso_iv::{
    bcch_lasso_iv, ridge_jackknife_iv, LassoIvConfig, LassoIvResult, RidgeIvResult,
};
pub use linalg::ColMat;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{dot, normal_cdf, normal_quantile, poly_real_roots};

    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn uniform(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.uniform().max(1e-12);
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    #[test]
    fn test_normal_cdf_quantile_roundtrip() {
        for &p in &[0.001, 0.025, 0.05, 0.5, 0.95, 0.975, 0.999] {
            let z = normal_quantile(p);
            let p2 = normal_cdf(z);
            assert!((p - p2).abs() < 1e-12, "p={p}, z={z}, p2={p2}");
        }
        assert!((normal_quantile(0.95) - 1.6448536269514722).abs() < 1e-12);
        assert!((normal_quantile(0.975) - 1.959963984540054).abs() < 1e-12);
    }

    #[test]
    fn test_quartic_roots() {
        // (x + 2)(x + 0.5)(x - 1)(x - 3) = (x^2 + 2.5x + 1)(x^2 - 4x + 3)
        // = x^4 - 1.5 x^3 - 6.0 x^2 + 3.5 x + 3
        let roots = poly_real_roots(&[3.0, 3.5, -6.0, -1.5, 1.0]);
        assert_eq!(roots.len(), 4);
        let expected = [-2.0, -0.5, 1.0, 3.0];
        for (r, e) in roots.iter().zip(expected.iter()) {
            assert!((r - e).abs() < 1e-10, "got {r}, expected {e}");
        }
    }

    #[test]
    fn test_exact_nxn_oracle_and_ujive_invariance() {
        let mut rng = Lcg::new(20261230);
        let n = 120;
        let k = 15;
        let l = 6;
        let true_beta = 1.75;

        let mut z = ColMat::zeros(n, k);
        for j in 0..k {
            for i in 0..n {
                z.set(i, j, rng.normal());
            }
        }
        let mut w = ColMat::zeros(n, l);
        for j in 0..l {
            for i in 0..n {
                w.set(i, j, if j == 0 { 1.0 } else { rng.normal() });
            }
        }

        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        let mut y_shifted = vec![0.0; n];
        for i in 0..n {
            let mut signal = 0.0;
            for j in 0..k {
                signal += (0.25 / (k as f64).sqrt()) * z.get(i, j);
            }
            let mut w_eff = 0.0;
            for j in 0..l {
                w_eff += (0.3 * (j as f64 + 1.0)) * w.get(i, j);
            }
            let u_common = rng.normal();
            // Heteroskedastic errors depending on Z_i0
            let het = (0.5 + z.get(i, 0).abs()).sqrt();
            let v = het * (0.7 * u_common + 0.7 * rng.normal());
            let eps = het * (0.8 * u_common + 0.6 * rng.normal());
            x[i] = signal + 0.5 * w_eff + v;
            y[i] = true_beta * x[i] + w_eff + eps;
            // Massive shift in covariate coefficients gamma -> UJIVE/IJIVE/HLIM/HFUL must be 100% invariant
            y_shifted[i] = y[i] + 1000.0 * w_eff;
        }

        let res1 = fit_all_core(&y, &x, &z, Some(&w), &[], HfulConfig::default(), &HdfeConfig::default());
        let res2 = fit_all_core(&y_shifted, &x, &z, Some(&w), &[], HfulConfig::default(), &HdfeConfig::default());

        assert!((res1.ujive.beta - res2.ujive.beta).abs() < 1e-9, "UJIVE invariance failed");
        assert!((res1.ijive.beta - res2.ijive.beta).abs() < 1e-9, "IJIVE invariance failed");
        assert!((res1.hlim.beta - res2.hlim.beta).abs() < 1e-9, "HLIM invariance failed");
        assert!((res1.hful.beta - res2.hful.beta).abs() < 1e-9, "HFUL invariance failed");

        // Compare Frobenius-trace identity against brute-force explicit N x N projection matrix P = U U'
        let u = &res1.basis.u;
        let mut p_mat = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for c in 0..u.ncols {
                    s += u.get(i, c) * u.get(j, c);
                }
                p_mat[i * n + j] = s;
            }
        }
        let mut q_xx_bf = 0.0;
        let mut q_xy_bf = 0.0;
        for i in 0..n {
            assert!((p_mat[i * n + i] - res1.basis.p_diag[i]).abs() < 1e-12);
            for j in 0..n {
                if i != j {
                    q_xx_bf += p_mat[i * n + j] * res1.x_tilde[i] * res1.x_tilde[j];
                    q_xy_bf += p_mat[i * n + j] * res1.x_tilde[i] * res1.y_tilde[j];
                }
            }
        }
        assert!((q_xx_bf - res1.basis.q_xx).abs() < 1e-10);
        assert!((q_xy_bf - res1.basis.q_xy).abs() < 1e-10);

        // Verify Mikusheva-Sun Jackknife AR at beta0 = 1.5 against explicit N x N double sum
        let ar = jackknife_ar_inversion(&res1.basis, &res1.y_tilde, &res1.x_tilde, 0.05);
        let b0 = 1.5;
        let (q_fast, phi_fast, _ar_fast) = ar.evaluate(b0);
        let mut e0 = vec![0.0; n];
        let mut me0 = vec![0.0; n];
        for i in 0..n {
            e0[i] = res1.y_tilde[i] - b0 * res1.x_tilde[i];
        }
        for i in 0..n {
            let mut pei = 0.0;
            for j in 0..n {
                pei += p_mat[i * n + j] * e0[j];
            }
            me0[i] = e0[i] - pei;
        }
        let mut q_bf = 0.0;
        let mut phi_bf = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let pij = p_mat[i * n + j];
                    q_bf += pij * e0[i] * e0[j];
                    let wi = e0[i] * me0[i] / (1.0 - p_mat[i * n + i]);
                    let wj = e0[j] * me0[j] / (1.0 - p_mat[j * n + j]);
                    phi_bf += pij * pij * wi * wj;
                }
            }
        }
        q_bf /= (res1.k_eff as f64).sqrt();
        phi_bf *= 2.0 / (res1.k_eff as f64);
        assert!((q_fast - q_bf).abs() < 1e-10, "Q mismatch: {q_fast} vs {q_bf}");
        assert!((phi_fast - phi_bf).abs() < 1e-10, "Phi mismatch: {phi_fast} vs {phi_bf}");
    }

    #[test]
    fn test_two_way_hdfe_absorption_orthogonality() {
        let mut rng = Lcg::new(987654321);
        let n = 500;
        let n_g1 = 25;
        let n_g2 = 15;
        let mut g1 = Vec::with_capacity(n);
        let mut g2 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        let mut z = ColMat::zeros(n, 4);
        for i in 0..n {
            let a = (rng.next_u64() as usize) % n_g1;
            let b = (rng.next_u64() as usize) % n_g2;
            g1.push(a);
            g2.push(b);
            let fe_val = 2.5 * (a as f64) - 1.7 * (b as f64);
            let z0 = rng.normal();
            for j in 0..4 {
                z.set(i, j, if j == 0 { z0 } else { rng.normal() });
            }
            let xi = 0.8 * z0 + 0.5 * fe_val + rng.normal();
            x.push(xi);
            y.push(2.0 * xi + fe_val + rng.normal());
        }

        let res = absorb_hdfe(&y, &x, &z, &[g1.clone(), g2.clone()], &HdfeConfig::default());
        // Verify residualized y_tilde has zero group sums in BOTH FE dimensions
        let mut sums1 = vec![0.0; n_g1];
        let mut sums2 = vec![0.0; n_g2];
        for i in 0..n {
            sums1[g1[i]] += res.y_tilde[i];
            sums2[g2[i]] += res.y_tilde[i];
        }
        let max_s1 = sums1.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_s2 = sums2.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(max_s1 < 1e-8, "FE dim 1 not absorbed: max_sum={max_s1}");
        assert!(max_s2 < 1e-8, "FE dim 2 not absorbed: max_sum={max_s2}");
        assert!(dot(&res.y_tilde, &res.p_w_y).abs() < 1e-7);
    }

    #[test]
    fn test_bcch_lasso_iv_high_dim_k_gt_n() {
        let mut rng = Lcg::new(424242);
        let n = 200;
        let k = 260; // K > N!
        let mut z = ColMat::zeros(n, k);
        for j in 0..k {
            for i in 0..n {
                z.set(i, j, rng.normal());
            }
        }
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let u = rng.normal();
            let v = 0.6 * u + 0.8 * rng.normal();
            let eps = 0.8 * u + 0.6 * rng.normal();
            // Sparse first stage: only instruments 0, 1, 2 are active
            x[i] = 0.8 * z.get(i, 0) - 0.6 * z.get(i, 1) + 0.5 * z.get(i, 2) + v;
            y[i] = 2.0 * x[i] + eps;
        }
        let res = bcch_lasso_iv(&y, &x, &z, &LassoIvConfig::default());
        assert!(res.selected_indices.contains(&0));
        assert!(res.selected_indices.contains(&1));
        assert!(res.selected_indices.contains(&2));
        assert!(res.selected_indices.len() <= 10, "selected too many: {:?}", res.selected_indices);
        assert!((res.beta_post_lasso - 2.0).abs() < 0.25, "beta_post={}", res.beta_post_lasso);
    }
}


//! Mikusheva & Sun (2022, REStud) Weak-Identification-Robust Inference with Many Instruments:
//! - Jackknife First-Stage Pre-test F_JK (a.k.a. eF / F_tilde) with 4.14 cutoff for 5% Wald size distortion
//! - Exact Jackknife Anderson-Rubin (AR_JK) test with cross-fit variance Phi_CF(beta_0)
//! - Exact O(N K^2) quartic polynomial confidence set inversion (zero grid discretization, zero N x N matrices)

use crate::estimators::ProjectionBasis;
use crate::linalg::{
    dot, frobenius_inner, frobenius_sq, normal_cdf, normal_quantile, poly_real_roots,
    weighted_gram, weighted_gram_triple,
};

const LEV_EPS: f64 = 1e-10;
/// Mikusheva & Sun (2022, Table 1) pre-test cutoff for 5% maximal size distortion of 5% JIVE Wald test.
pub const MIKUSHEVA_SUN_FJK_CUTOFF_5PCT: f64 = 4.14;

#[derive(Debug, Clone)]
pub struct FjkResult {
    /// Mikusheva-Sun (2022) jackknife pre-test F_JK = Q_xx / sqrt(K * Upsilon_hat).
    pub f_jk: f64,
    /// Cross-fit variance estimate Upsilon_hat of (1/sqrt(K)) sum_{i != j} P_ij v_i v_j.
    pub upsilon_hat: f64,
    /// Classical homoskedastic first-stage F statistic for reference.
    pub f_classic: f64,
    /// One-sided p-value under complete irrelevance H_0: pi = 0 (F_JK ~ N(0, 1)).
    pub p_value_irrelevance: f64,
    /// True if F_JK > 4.14 (Mikusheva-Sun 2022 threshold for JIVE Wald test validity at 5% distortion).
    pub strong_for_jive_wald: bool,
    pub k_eff: usize,
}

/// Compute Mikusheva & Sun (2022) jackknife pre-test F_JK in O(N K^2) with zero N x N matrices.
pub fn mikusheva_sun_f_jk(
    basis: &ProjectionBasis,
    x_tilde: &[f64],
    absorbed_dof: usize,
) -> FjkResult {
    let n = basis.n;
    let k = basis.k_eff;
    let k_f = k as f64;

    // Cross-fit weights w2_i = x_i * (M x)_i / (1 - P_ii)
    let mut w2 = vec![0.0; n];
    let mut diag_sq = 0.0;
    for i in 0..n {
        let m_ii = 1.0 - basis.p_diag[i];
        if m_ii > LEV_EPS {
            let mx_i = x_tilde[i] - basis.px[i];
            let wi = x_tilde[i] * mx_i / m_ii;
            w2[i] = wi;
            let t = basis.p_diag[i] * wi;
            diag_sq += t * t;
        }
    }

    let a2 = weighted_gram(&basis.u, &w2);
    let s22 = frobenius_sq(&a2) - diag_sq;
    let upsilon_hat = (2.0 / k_f) * s22;

    let f_jk = if upsilon_hat > 0.0 {
        basis.q_xx / (k_f * upsilon_hat).sqrt()
    } else {
        f64::NAN
    };

    // Classical first-stage F = ((x'Px) / K) / ((x'Mx) / (N - K - L))
    let xpx = dot(&basis.cx, &basis.cx);
    let xmx = (basis.xx - xpx).max(1e-30);
    let df_denom = (n.saturating_sub(k + absorbed_dof)).max(1) as f64;
    let f_classic = (xpx / k_f) / (xmx / df_denom);

    let p_value_irrelevance = if f_jk.is_finite() {
        1.0 - normal_cdf(f_jk)
    } else {
        f64::NAN
    };

    FjkResult {
        f_jk,
        upsilon_hat,
        f_classic,
        p_value_irrelevance,
        strong_for_jive_wald: f_jk.is_finite() && f_jk > MIKUSHEVA_SUN_FJK_CUTOFF_5PCT,
        k_eff: k,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArTopology {
    Bounded,
    DisjointUnbounded,
    UnboundedAll,
    Empty,
}

#[derive(Debug, Clone, Copy)]
pub struct ArInterval {
    pub low: f64,
    pub high: f64,
}

#[derive(Debug, Clone)]
pub struct ArConfidenceSet {
    pub alpha: f64,
    pub one_sided: bool,
    pub critical_value: f64,
    pub topology: ArTopology,
    pub intervals: Vec<ArInterval>,
}

#[derive(Debug, Clone)]
pub struct JackknifeArResult {
    /// Quadratic numerator coefficients Q(b) = q[0] + q[1]*b + q[2]*b^2.
    pub q_coeffs: [f64; 3],
    /// Exact degree-4 cross-fit variance polynomial Phi_CF(b) = sum_{m=0}^4 c[m] b^m.
    pub phi_coeffs: [f64; 5],
    /// Mikusheva-Sun (2022) preferred one-sided confidence set: {b : AR_JK(b) <= z_{1-alpha}}.
    pub cs_one_sided: ArConfidenceSet,
    /// Two-sided confidence set: {b : |AR_JK(b)| <= z_{1-alpha/2}}.
    pub cs_two_sided: ArConfidenceSet,
    /// Minimizer of AR_JK(b) (point estimate closest to zero AR statistic).
    pub beta_min_ar: f64,
    /// Minimum value of AR_JK(b).
    pub min_ar_stat: f64,
}

impl JackknifeArResult {
    /// Evaluate Q(beta_0), Phi_CF(beta_0), and AR_JK(beta_0) in O(1) from exact polynomial coefficients.
    pub fn evaluate(&self, beta0: f64) -> (f64, f64, f64) {
        let q = self.q_coeffs[0] + beta0 * (self.q_coeffs[1] + beta0 * self.q_coeffs[2]);
        let phi = self.phi_coeffs[0]
            + beta0
                * (self.phi_coeffs[1]
                    + beta0
                        * (self.phi_coeffs[2]
                            + beta0 * (self.phi_coeffs[3] + beta0 * self.phi_coeffs[4])));
        let ar = if phi > 0.0 { q / phi.sqrt() } else { f64::NAN };
        (q, phi, ar)
    }
}

fn invert_quartic_set(
    q_coeffs: [f64; 3],
    phi_coeffs: [f64; 5],
    alpha: f64,
    one_sided: bool,
) -> ArConfidenceSet {
    let z = if one_sided {
        normal_quantile(1.0 - alpha)
    } else {
        normal_quantile(1.0 - 0.5 * alpha)
    };
    let z2 = z * z;

    // P(b) = Q(b)^2 - z^2 * Phi_CF(b)
    let [q0, q1, q2] = q_coeffs;
    let [c0, c1, c2, c3, c4] = phi_coeffs;
    let poly = [
        q0 * q0 - z2 * c0,
        2.0 * q0 * q1 - z2 * c1,
        q1 * q1 + 2.0 * q0 * q2 - z2 * c2,
        2.0 * q1 * q2 - z2 * c3,
        q2 * q2 - z2 * c4,
    ];

    let mut breakpoints = poly_real_roots(&poly);
    // Also include roots of Phi_CF(b) = 0 in case Phi_CF touches zero
    let mut phi_roots = poly_real_roots(&phi_coeffs);
    breakpoints.append(&mut phi_roots);
    breakpoints.sort_by(|a, b| a.total_cmp(b));
    breakpoints.dedup_by(|a, b| (*a - *b).abs() < 1e-12 * (a.abs() + b.abs()).max(f64::MIN_POSITIVE));

    let eval_accept = |b: f64| -> bool {
        let q = q0 + b * (q1 + b * q2);
        let phi = c0 + b * (c1 + b * (c2 + b * (c3 + b * c4)));
        if phi <= 0.0 {
            return false;
        }
        let ar = q / phi.sqrt();
        if one_sided {
            ar <= z + 1e-12
        } else {
            ar.abs() <= z + 1e-12
        }
    };

    // Build test points in each open interval partitioned by breakpoints
    let mut intervals: Vec<ArInterval> = Vec::new();
    let m = breakpoints.len();
    for seg in 0..=m {
        let (low, high, probe) = if m == 0 {
            (f64::NEG_INFINITY, f64::INFINITY, 0.0)
        } else if seg == 0 {
            let r = breakpoints[0];
            let step = 1.0 + r.abs();
            (f64::NEG_INFINITY, r, r - step)
        } else if seg == m {
            let l = breakpoints[m - 1];
            let step = 1.0 + l.abs();
            (l, f64::INFINITY, l + step)
        } else {
            let l = breakpoints[seg - 1];
            let r = breakpoints[seg];
            (l, r, 0.5 * (l + r))
        };

        if eval_accept(probe) {
            if let Some(last) = intervals.last_mut() {
                if last.high == low && eval_accept(low) {
                    last.high = high;
                    continue;
                }
            }
            intervals.push(ArInterval { low, high });
        }
    }

    for &r in &breakpoints {
        if eval_accept(r) && !intervals.iter().any(|iv| iv.low <= r && r <= iv.high) {
            intervals.push(ArInterval { low: r, high: r });
        }
    }
    intervals.sort_by(|a,b| a.low.total_cmp(&b.low));
    let topology = if intervals.is_empty() {
        ArTopology::Empty
    } else if intervals.len() == 1
        && intervals[0].low.is_infinite()
        && intervals[0].high.is_infinite()
    {
        ArTopology::UnboundedAll
    } else if intervals.iter().any(|iv| iv.low.is_infinite() || iv.high.is_infinite()) {
        ArTopology::DisjointUnbounded
    } else {
        ArTopology::Bounded
    };

    ArConfidenceSet {
        alpha,
        one_sided,
        critical_value: z,
        topology,
        intervals,
    }
}

/// Compute exact Mikusheva & Sun (2022) Jackknife AR polynomial representation and confidence sets.
/// Complexity: O(N K^2) for one fused triple weighted-Gram pass + O(1) exact quartic inversion.
pub fn jackknife_ar_inversion(
    basis: &ProjectionBasis,
    y_tilde: &[f64],
    x_tilde: &[f64],
    alpha: f64,
) -> JackknifeArResult {
    let n = basis.n;
    let k_f = basis.k_eff as f64;
    let inv_sqrt_k = 1.0 / k_f.sqrt();

    let q_coeffs = [
        basis.q_yy * inv_sqrt_k,
        -2.0 * basis.q_xy * inv_sqrt_k,
        basis.q_xx * inv_sqrt_k,
    ];

    let mut w0 = vec![0.0; n];
    let mut w1 = vec![0.0; n];
    let mut w2 = vec![0.0; n];

    let mut d00 = 0.0;
    let mut d01 = 0.0;
    let mut d11 = 0.0;
    let mut d02 = 0.0;
    let mut d12 = 0.0;
    let mut d22 = 0.0;

    for i in 0..n {
        let m_ii = 1.0 - basis.p_diag[i];
        if m_ii > LEV_EPS {
            let my_i = y_tilde[i] - basis.py[i];
            let mx_i = x_tilde[i] - basis.px[i];
            let inv_m = 1.0 / m_ii;
            let a0 = y_tilde[i] * my_i * inv_m;
            let a1 = (y_tilde[i] * mx_i + x_tilde[i] * my_i) * inv_m;
            let a2 = x_tilde[i] * mx_i * inv_m;
            w0[i] = a0;
            w1[i] = a1;
            w2[i] = a2;

            let p2 = basis.p_diag[i] * basis.p_diag[i];
            d00 += p2 * a0 * a0;
            d01 += p2 * a0 * a1;
            d11 += p2 * a1 * a1;
            d02 += p2 * a0 * a2;
            d12 += p2 * a1 * a2;
            d22 += p2 * a2 * a2;
        }
    }

    let (a0, a1, a2) = weighted_gram_triple(&basis.u, &w0, &w1, &w2);
    let s00 = frobenius_sq(&a0) - d00;
    let s01 = frobenius_inner(&a0, &a1) - d01;
    let s11 = frobenius_sq(&a1) - d11;
    let s02 = frobenius_inner(&a0, &a2) - d02;
    let s12 = frobenius_inner(&a1, &a2) - d12;
    let s22 = frobenius_sq(&a2) - d22;

    let scale = 2.0 / k_f;
    let phi_coeffs = [
        scale * s00,
        -2.0 * scale * s01,
        scale * (s11 + 2.0 * s02),
        -2.0 * scale * s12,
        scale * s22,
    ];

    let cs_one_sided = invert_quartic_set(q_coeffs, phi_coeffs, alpha, true);
    let cs_two_sided = invert_quartic_set(q_coeffs, phi_coeffs, alpha, false);

    // Find minimizer of AR_JK(b) near JIVE2 / HLIM center (stationary points of Q^2 / Phi)
    let beta_center = if basis.q_xx.abs() > 1e-18 {
        basis.q_xy / basis.q_xx
    } else {
        0.0
    };
    let mut best_b = beta_center;
    let mut best_ar = f64::INFINITY;
    let eval_ar = |b: f64| -> f64 {
        let q = q_coeffs[0] + b * (q_coeffs[1] + b * q_coeffs[2]);
        let phi = phi_coeffs[0]
            + b * (phi_coeffs[1]
                + b * (phi_coeffs[2] + b * (phi_coeffs[3] + b * phi_coeffs[4])));
        if phi > 0.0 {
            q / phi.sqrt()
        } else {
            f64::INFINITY
        }
    };
    // Exact derivative of Q(b) / sqrt(Phi(b)) = 0  <=>  2 Q'(b) Phi(b) - Q(b) Phi'(b) = 0 (degree 5 -> search around Q=0 + Q'=0 + golden)
    let mut candidates = vec![beta_center];
    candidates.extend(poly_real_roots(&q_coeffs));
    if q_coeffs[2].abs() > 1e-18 {
        candidates.push(-q_coeffs[1] / (2.0 * q_coeffs[2]));
    }
    for iv in &cs_one_sided.intervals {
        if iv.low.is_finite() && iv.high.is_finite() {
            candidates.push(0.5 * (iv.low + iv.high));
        }
    }
    for &c in &candidates {
        let v = eval_ar(c);
        if v < best_ar {
            best_ar = v;
            best_b = c;
        }
    }

    JackknifeArResult {
        q_coeffs,
        phi_coeffs,
        cs_one_sided,
        cs_two_sided,
        beta_min_ar: best_b,
        min_ar_stat: best_ar,
    }
}

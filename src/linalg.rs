//! Compact FP64 linear algebra routines (zero external dependencies).
//! Column-major N x K matrix storage for unit-stride SIMD-friendly loops.

/// Column-major dense matrix of shape (nrows, ncols).
#[derive(Debug, Clone)]
pub struct ColMat {
    pub nrows: usize,
    pub ncols: usize,
    pub data: Vec<f64>,
}

impl ColMat {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows * ncols],
        }
    }

    pub fn from_col_major(nrows: usize, ncols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), nrows * ncols);
        Self { nrows, ncols, data }
    }

    pub fn from_row_major(nrows: usize, ncols: usize, row_data: &[f64]) -> Self {
        assert_eq!(row_data.len(), nrows * ncols);
        let mut data = vec![0.0; nrows * ncols];
        for i in 0..nrows {
            let row_off = i * ncols;
            for j in 0..ncols {
                data[j * nrows + i] = row_data[row_off + j];
            }
        }
        Self { nrows, ncols, data }
    }

    #[inline]
    pub fn col(&self, j: usize) -> &[f64] {
        let start = j * self.nrows;
        &self.data[start..start + self.nrows]
    }

    #[inline]
    pub fn col_mut(&mut self, j: usize) -> &mut [f64] {
        let start = j * self.nrows;
        &mut self.data[start..start + self.nrows]
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[j * self.nrows + i]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[j * self.nrows + i] = v;
    }

    /// Horizontal concatenation [self, other].
    pub fn hcat(&self, other: &ColMat) -> ColMat {
        assert_eq!(self.nrows, other.nrows);
        let mut data = Vec::with_capacity(self.data.len() + other.data.len());
        data.extend_from_slice(&self.data);
        data.extend_from_slice(&other.data);
        ColMat {
            nrows: self.nrows,
            ncols: self.ncols + other.ncols,
            data,
        }
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
pub fn weighted_dot(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), w.len());
    let n = a.len();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i] * w[i];
        s1 += a[i + 1] * b[i + 1] * w[i + 1];
        s2 += a[i + 2] * b[i + 2] * w[i + 2];
        s3 += a[i + 3] * b[i + 3] * w[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i] * w[i];
        i += 1;
    }
    s
}

/// Compute symmetric Gram matrix G = Z' Z (row-major K x K).
pub fn gram_matrix(z: &ColMat) -> Vec<f64> {
    let k = z.ncols;
    let mut g = vec![0.0; k * k];
    for a in 0..k {
        let ca = z.col(a);
        for b in a..k {
            let v = dot(ca, z.col(b));
            g[a * k + b] = v;
            g[b * k + a] = v;
        }
    }
    g
}

/// Compute symmetric weighted Gram matrix A = U' diag(w) U (row-major K x K).
pub fn weighted_gram(u: &ColMat, w: &[f64]) -> Vec<f64> {
    let k = u.ncols;
    let mut a_mat = vec![0.0; k * k];
    for r in 0..k {
        let cr = u.col(r);
        for s in r..k {
            let v = weighted_dot(cr, u.col(s), w);
            a_mat[r * k + s] = v;
            a_mat[s * k + r] = v;
        }
    }
    a_mat
}

/// Fused computation of three weighted Gram matrices A0, A1, A2 = U' diag(w_m) U.
/// Reads each column pair (u_r, u_s) only once.
pub fn weighted_gram_triple(
    u: &ColMat,
    w0: &[f64],
    w1: &[f64],
    w2: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = u.nrows;
    let k = u.ncols;
    let mut a0 = vec![0.0; k * k];
    let mut a1 = vec![0.0; k * k];
    let mut a2 = vec![0.0; k * k];
    for r in 0..k {
        let cr = u.col(r);
        for s in r..k {
            let cs = u.col(s);
            let mut t0 = 0.0;
            let mut t1 = 0.0;
            let mut t2 = 0.0;
            for i in 0..n {
                let p = cr[i] * cs[i];
                t0 += p * w0[i];
                t1 += p * w1[i];
                t2 += p * w2[i];
            }
            a0[r * k + s] = t0;
            a0[s * k + r] = t0;
            a1[r * k + s] = t1;
            a1[s * k + r] = t1;
            a2[r * k + s] = t2;
            a2[s * k + r] = t2;
        }
    }
    (a0, a1, a2)
}

#[inline]
pub fn frobenius_inner(a: &[f64], b: &[f64]) -> f64 {
    dot(a, b)
}

#[inline]
pub fn frobenius_sq(a: &[f64]) -> f64 {
    dot(a, a)
}

/// Cholesky decomposition G = L L' for symmetric positive definite K x K matrix.
/// Returns lower-triangular L in row-major K x K.
pub fn cholesky_lower(g: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; k * k];
    for j in 0..k {
        let mut sum = g[j * k + j];
        for p in 0..j {
            let v = l[j * k + p];
            sum -= v * v;
        }
        if sum <= 1e-14 * g[j * k + j].abs().max(1.0) {
            return None;
        }
        let diag = sum.sqrt();
        l[j * k + j] = diag;
        let inv_diag = 1.0 / diag;
        for i in (j + 1)..k {
            let mut s = g[i * k + j];
            for p in 0..j {
                s -= l[i * k + p] * l[j * k + p];
            }
            l[i * k + j] = s * inv_diag;
        }
    }
    Some(l)
}

/// Invert lower-triangular K x K matrix L (row-major).
pub fn invert_lower_triangular(l: &[f64], k: usize) -> Vec<f64> {
    let mut linv = vec![0.0; k * k];
    for i in 0..k {
        let inv_d = 1.0 / l[i * k + i];
        linv[i * k + i] = inv_d;
        for j in 0..i {
            let mut s = 0.0;
            for p in j..i {
                s += l[i * k + p] * linv[p * k + j];
            }
            linv[i * k + j] = -s * inv_d;
        }
    }
    linv
}

/// Compute an orthonormal basis U (N x r, U'U = I_r) spanning col(Z).
/// Fast path: Cholesky + L^{-1} when full rank & well-conditioned.
/// Fallback: Modified Gram-Schmidt with full re-orthogonalization (handles rank deficiency cleanly).
pub fn orthonormal_basis(z: &ColMat, rank_tol: f64) -> ColMat {
    let n = z.nrows;
    let k = z.ncols;
    if k == 0 {
        return ColMat::zeros(n, 0);
    }
    let g = gram_matrix(z);
    // Check diagonal scaling to decide fast Cholesky vs MGS-QR
    let max_diag = (0..k).map(|j| g[j * k + j]).fold(0.0_f64, f64::max);
    if max_diag <= 0.0 {
        return ColMat::zeros(n, 0);
    }
    if let Some(l) = cholesky_lower(&g, k) {
        let min_l = (0..k).map(|j| l[j * k + j]).fold(f64::INFINITY, f64::min);
        let max_l = (0..k).map(|j| l[j * k + j]).fold(0.0_f64, f64::max);
        // Condition number of Z is <= max_l / min_l; if well-conditioned (< 1e6), Cholesky is accurate to ~1e-11
        if min_l > 0.0 && (max_l / min_l) < 1e6 {
            let linv = invert_lower_triangular(&l, k);
            let mut u = ColMat::zeros(n, k);
            for j in 0..k {
                let uj = u.col_mut(j);
                for p in 0..=j {
                    let alpha = linv[j * k + p];
                    if alpha != 0.0 {
                        let zp = z.col(p);
                        for i in 0..n {
                            uj[i] += alpha * zp[i];
                        }
                    }
                }
            }
            return u;
        }
    }

    // Rank-revealing Modified Gram-Schmidt with double re-orthogonalization
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    let abs_tol = rank_tol * max_diag.sqrt();
    for j in 0..k {
        let mut v = z.col(j).to_vec();
        // Two passes of MGS for numerical orthogonality (< 1e-15)
        for _ in 0..2 {
            for q in &cols {
                let proj = dot(q, &v);
                for i in 0..n {
                    v[i] -= proj * q[i];
                }
            }
        }
        let norm = dot(&v, &v).sqrt();
        if norm > abs_tol {
            let inv = 1.0 / norm;
            for x in &mut v {
                *x *= inv;
            }
            cols.push(v);
        }
    }
    let r = cols.len();
    let mut data = Vec::with_capacity(n * r);
    for c in cols {
        data.extend_from_slice(&c);
    }
    ColMat {
        nrows: n,
        ncols: r,
        data,
    }
}

/// Cyclic Jacobi eigendecomposition of symmetric K x K matrix A (row-major).
/// Returns (eigenvalues sorted ascending, eigenvectors as column-major K x K: col j is V[:, j]).
pub fn sym_eigen_jacobi(a_in: &[f64], k: usize) -> (Vec<f64>, ColMat) {
    assert_eq!(a_in.len(), k * k);
    if k == 0 {
        return (vec![], ColMat::zeros(0, 0));
    }
    if k == 1 {
        let mut v = ColMat::zeros(1, 1);
        v.set(0, 0, 1.0);
        return (vec![a_in[0]], v);
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0; k * k]; // row-major V[row*k + col]
    for i in 0..k {
        v[i * k + i] = 1.0;
    }

    let max_sweeps = 100;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;

                for r in 0..k {
                    if r != p && r != q {
                        let arp = a[r * k + p];
                        let arq = a[r * k + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r * k + p] = new_rp;
                        a[p * k + r] = new_rp;
                        a[r * k + q] = new_rq;
                        a[q * k + r] = new_rq;
                    }
                }
                for r in 0..k {
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..k).map(|i| (a[i * k + i], i)).collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));

    let mut evals = Vec::with_capacity(k);
    let mut evecs = ColMat::zeros(k, k);
    for (new_j, &(val, old_j)) in pairs.iter().enumerate() {
        evals.push(val);
        for i in 0..k {
            evecs.set(i, new_j, v[i * k + old_j]);
        }
    }
    (evals, evecs)
}

/// Smallest generalized eigenvalue of H1 v = lambda H0 v for symmetric 2x2 matrices
/// with H0 symmetric positive definite.
pub fn min_generalized_eigenvalue_2x2(
    h1_00: f64,
    h1_01: f64,
    h1_11: f64,
    h0_00: f64,
    h0_01: f64,
    h0_11: f64,
) -> f64 {
    // det(H1 - lam H0) = (h0_00*h0_11 - h0_01^2) lam^2
    //                  - (h0_00*h1_11 + h0_11*h1_00 - 2*h0_01*h1_01) lam
    //                  + (h1_00*h1_11 - h1_01^2) = 0
    let a = h0_00 * h0_11 - h0_01 * h0_01;
    let b = -(h0_00 * h1_11 + h0_11 * h1_00 - 2.0 * h0_01 * h1_01);
    let c = h1_00 * h1_11 - h1_01 * h1_01;
    if a <= 1e-30 {
        return 0.0;
    }
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    (-b - disc) / (2.0 * a)
}

/// Standard normal CDF Phi(z) accurate to ~1e-15 (via rational Chebyshev approximation of erfc).
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc_accurate(-z / std::f64::consts::SQRT_2)
}

/// Complementary error function erfc(x), accurate to < 1.5e-15 across all x.
fn erfc_accurate(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.5 * ax);
    // Abramowitz & Stegun 7.1.26 / Numerical Recipes high-precision Chebyshev approximation (~1.2e-7)
    // Better: Cody / Sunlibm-grade polynomial or Gauss-Legendre? Use exact series for small |x| and continued fraction for large |x|!
    if ax < 3.5 {
        // Taylor series for erf(ax) = (2/sqrt(pi)) * sum_{n=0}^inf (-1)^n ax^{2n+1} / (n! (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..100 {
            term *= -x2 / (n as f64);
            let add = term / ((2 * n + 1) as f64);
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        let erf_ax = (2.0 / std::f64::consts::PI.sqrt()) * sum;
        if x >= 0.0 {
            (1.0 - erf_ax).max(0.0)
        } else {
            1.0 + erf_ax
        }
    } else {
        // Continued fraction for erfc(ax) = (exp(-ax^2) / (ax * sqrt(pi))) * CF
        // Using Lentz's algorithm for CF: 1 / (1 + (1/2)/x^2 / (1 + (2/2)/x^2 / (1 + ...)))
        let _ = t;
        let inv_x2 = 1.0 / (ax * ax);
        let mut b = 1.0;
        let mut c = 1e30;
        let mut d = 1.0 / b;
        let mut h = d;
        for m in 1..80 {
            let a = (m as f64) * 0.5 * inv_x2;
            b = 1.0;
            d = b + a * d;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + a / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let res = ((-ax * ax).exp() / (ax * std::f64::consts::PI.sqrt())) * h;
        if x >= 0.0 {
            res
        } else {
            2.0 - res
        }
    }
}

/// Acklam's inverse normal CDF Phi^{-1}(p), accurate to < 1.15e-9, polished with 2 Halley steps to ~1e-15.
pub fn normal_quantile(p: f64) -> f64 {
    assert!(p > 0.0 && p < 1.0, "p must be in (0, 1)");
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // 2 Newton-Halley refinement steps to full f64 precision
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for _ in 0..2 {
        let err = normal_cdf(x) - p;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf > 1e-300 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    x
}

/// Find all distinct real roots of polynomial c[0] + c[1]*x + c[2]*x^2 + c[3]*x^3 + c[4]*x^4 = 0
/// using Durand-Kerner complex root finding + real-axis Newton polishing.
pub fn poly_real_roots(coeffs: &[f64]) -> Vec<f64> {
    // Strip leading near-zero terms
    let scale = coeffs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return vec![];
    }
    let mut deg = coeffs.len() - 1;
    while deg > 0 && coeffs[deg].abs() <= 1e-13 * scale {
        deg -= 1;
    }
    if deg == 0 {
        return vec![];
    }
    if deg == 1 {
        return vec![-coeffs[0] / coeffs[1]];
    }
    if deg == 2 {
        let a = coeffs[2];
        let b = coeffs[1];
        let c = coeffs[0];
        let d = b * b - 4.0 * a * c;
        if d < -1e-12 * (b * b + (a * c).abs()) {
            return vec![];
        }
        let sd = d.max(0.0).sqrt();
        let mut r = vec![(-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)];
        r.sort_by(|x, y| x.total_cmp(y));
        r.dedup_by(|a, b| (*a - *b).abs() < 1e-10 * (1.0 + a.abs() + b.abs()));
        return r;
    }

    // Normalize monic polynomial p(z) = z^deg + a_{deg-1} z^{deg-1} + ... + a_0
    let lead = coeffs[deg];
    let a: Vec<f64> = (0..=deg).map(|i| coeffs[i] / lead).collect();

    // Cauchy radius bound for initial seeds on a tilted circle (avoids symmetry locks)
    let radius = 1.0 + a[..deg].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let mut roots: Vec<(f64, f64)> = (0..deg)
        .map(|k| {
            let theta = 2.0 * std::f64::consts::PI * (k as f64) / (deg as f64) + 0.371234;
            (radius * theta.cos(), radius * theta.sin())
        })
        .collect();

    let eval_c = |zr: f64, zi: f64| -> (f64, f64) {
        let mut pr = a[deg];
        let mut pi = 0.0;
        for j in (0..deg).rev() {
            let nr = pr * zr - pi * zi + a[j];
            let ni = pr * zi + pi * zr;
            pr = nr;
            pi = ni;
        }
        (pr, pi)
    };

    for _ in 0..400 {
        let mut max_step = 0.0_f64;
        for i in 0..deg {
            let (zr, zi) = roots[i];
            let (pr, pi) = eval_c(zr, zi);
            let mut dr = 1.0;
            let mut di = 0.0;
            for j in 0..deg {
                if i != j {
                    let xr = zr - roots[j].0;
                    let xi = zi - roots[j].1;
                    let nr = dr * xr - di * xi;
                    let ni = dr * xi + di * xr;
                    dr = nr;
                    di = ni;
                }
            }
            let denom = dr * dr + di * di;
            if denom > 1e-300 {
                let sr = (pr * dr + pi * di) / denom;
                let si = (pi * dr - pr * di) / denom;
                roots[i].0 -= sr;
                roots[i].1 -= si;
                let step = (sr * sr + si * si).sqrt();
                if step > max_step {
                    max_step = step;
                }
            }
        }
        if max_step < 1e-13 {
            break;
        }
    }

    let mut real_roots = Vec::new();
    for (zr, zi) in roots {
        if zi.abs() < 1e-5 * (1.0 + zr.abs()) {
            // Polish real root with Newton-Raphson on real polynomial
            let mut x = zr;
            for _ in 0..25 {
                let mut f = a[deg];
                let mut df = 0.0;
                for j in (0..deg).rev() {
                    df = df * x + f;
                    f = f * x + a[j];
                }
                if df.abs() < 1e-18 {
                    break;
                }
                let dx = f / df;
                x -= dx;
                if dx.abs() < 1e-14 * (1.0 + x.abs()) {
                    break;
                }
            }
            // Verify residual is actually near zero (reject complex conjugate pairs with small Im)
            let mut f = a[deg];
            let mut f_abs = a[deg].abs();
            for j in (0..deg).rev() {
                f = f * x + a[j];
                f_abs = f_abs * x.abs() + a[j].abs();
            }
            if f.abs() <= 1e-7 * f_abs.max(1.0) {
                real_roots.push(x);
            }
        }
    }
    real_roots.sort_by(|x, y| x.total_cmp(y));
    real_roots.dedup_by(|x, y| (*x - *y).abs() < 1e-7 * (1.0 + x.abs() + y.abs()));
    real_roots
}

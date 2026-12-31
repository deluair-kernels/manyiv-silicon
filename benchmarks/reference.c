/*
 * Clang -O3 C Reference Implementation for `manyiv-silicon`
 *
 * Implements the exact zero-(N x N) Many-Weak-IV pipeline:
 *   1. Gram matrix G = Z' Z
 *   2. Cholesky G = L L' and lower-triangular inversion L^{-1}
 *   3. Orthonormal basis U = Z L^{-T}
 *   4. Leverage diagonals P_ii = ||u_i||^2 and projections Py, Px
 *   5. OLS, 2SLS, JIVE1, JIVE2, HLIM, HFUL + exact CSHNW (2012) many-IV HC SEs
 *   6. Mikusheva-Sun (2022) F_JK pre-test and exact quartic Jackknife-AR coefficients
 *
 * Reads the exact same MANYIV01 binary input and writes the exact same 200-byte binary
 * output as the Apple Silicon ARM64+NEON Mach-O executable and Rust `manyiv-cli bench-bin`.
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_CORE 0x4D414E5949563031ULL
#define LEV_EPS 1e-10

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static double dot_vec(const double *a, const double *b, size_t n) {
    double s = 0.0;
#pragma clang loop vectorize(enable) interleave_count(4)
    for (size_t i = 0; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

static double compute_cshnw_se(
    const double *y,
    const double *x,
    const double *u,
    const double *p_diag,
    double beta,
    double denom_h,
    size_t n_pad,
    size_t k,
    double *err,
    double *x_perp,
    double *px_perp,
    double *w_cross
) {
    double ee = 0.0, xe = 0.0;
    for (size_t i = 0; i < n_pad; i++) {
        double ei = y[i] - beta * x[i];
        err[i] = ei;
        ee += ei * ei;
        xe += x[i] * ei;
    }
    double gamma = (ee > 1e-30) ? (xe / ee) : 0.0;
    for (size_t i = 0; i < n_pad; i++) {
        double xp = x[i] - gamma * err[i];
        x_perp[i] = xp;
        w_cross[i] = err[i] * xp;
        px_perp[i] = 0.0;
    }
    for (size_t c = 0; c < k; c++) {
        const double *uc = u + c * n_pad;
        double cj = dot_vec(uc, x_perp, n_pad);
        for (size_t i = 0; i < n_pad; i++) {
            px_perp[i] += cj * uc[i];
        }
    }
    double term1 = 0.0, diag2 = 0.0;
    for (size_t i = 0; i < n_pad; i++) {
        double jxp = (px_perp[i] - p_diag[i] * x_perp[i]) * err[i];
        term1 += jxp * jxp;
        double d2 = p_diag[i] * w_cross[i];
        diag2 += d2 * d2;
    }
    double frob_sq = 0.0;
    for (size_t r = 0; r < k; r++) {
        const double *ur = u + r * n_pad;
        for (size_t s = r; s < k; s++) {
            const double *us = u + s * n_pad;
            double acc = 0.0;
#pragma clang loop vectorize(enable) interleave_count(4)
            for (size_t i = 0; i < n_pad; i++) {
                acc += ur[i] * us[i] * w_cross[i];
            }
            double mult = (r == s) ? 1.0 : 2.0;
            frob_sq += mult * acc * acc;
        }
    }
    double term2 = frob_sq - diag2;
    double sigma = term1 + term2;
    if (sigma < 0.1 * term1) sigma = 0.1 * term1;
    if (sigma < 0.0) sigma = 0.0;
    return sqrt(sigma) / fabs(denom_h);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 2;
    }
    int fd_in = open(argv[1], O_RDONLY);
    if (fd_in < 0) return 3;

    uint64_t hdr[8];
    if (read(fd_in, hdr, 64) != 64) return 4;
    if (hdr[0] != MAGIC_CORE) return 5;

    size_t n = (size_t)hdr[1];
    size_t k = (size_t)hdr[2];
    size_t n_pad = (size_t)hdr[3];
    double fuller_c;
    memcpy(&fuller_c, &hdr[4], sizeof(double));

    size_t in_size = 64 + (2 + k) * n_pad * sizeof(double);
    void *in_map = mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, fd_in, 0);
    close(fd_in);
    if (in_map == MAP_FAILED) return 6;

    const double *y = (const double *)((const char *)in_map + 64);
    const double *x = y + n_pad;
    const double *z = x + n_pad;

    double *u = (double *)calloc(k * n_pad, sizeof(double));
    double *g = (double *)calloc(k * k, sizeof(double));
    double *l_mat = (double *)calloc(k * k, sizeof(double));
    double *l_inv = (double *)calloc(k * k, sizeof(double));
    double *cy = (double *)calloc(k, sizeof(double));
    double *cx = (double *)calloc(k, sizeof(double));
    double *p_diag = (double *)calloc(n_pad, sizeof(double));
    double *py = (double *)calloc(n_pad, sizeof(double));
    double *px = (double *)calloc(n_pad, sizeof(double));
    double *w0 = (double *)calloc(n_pad, sizeof(double));
    double *w1 = (double *)calloc(n_pad, sizeof(double));
    double *w2 = (double *)calloc(n_pad, sizeof(double));
    double *err = (double *)calloc(n_pad, sizeof(double));
    double *x_perp = (double *)calloc(n_pad, sizeof(double));
    double *px_perp = (double *)calloc(n_pad, sizeof(double));
    double *w_cross = (double *)calloc(n_pad, sizeof(double));

    uint64_t t0 = now_ns();

    // Stage 1: Gram G = Z' Z
    for (size_t a = 0; a < k; a++) {
        const double *za = z + a * n_pad;
        for (size_t b = a; b < k; b++) {
            double v = dot_vec(za, z + b * n_pad, n_pad);
            g[a * k + b] = v;
            g[b * k + a] = v;
        }
    }

    // Stage 2A: Cholesky G = L L'
    for (size_t j = 0; j < k; j++) {
        double s = g[j * k + j];
        for (size_t p = 0; p < j; p++) {
            double lp = l_mat[j * k + p];
            s -= lp * lp;
        }
        if (s < 1e-15) s = 1e-15;
        double diag = sqrt(s);
        l_mat[j * k + j] = diag;
        double inv_d = 1.0 / diag;
        for (size_t i = j + 1; i < k; i++) {
            double si = g[i * k + j];
            for (size_t p = 0; p < j; p++) {
                si -= l_mat[i * k + p] * l_mat[j * k + p];
            }
            l_mat[i * k + j] = si * inv_d;
        }
    }

    // Stage 2B: Invert L -> L_inv
    for (size_t i = 0; i < k; i++) {
        double inv_d = 1.0 / l_mat[i * k + i];
        l_inv[i * k + i] = inv_d;
        for (size_t j = 0; j < i; j++) {
            double s = 0.0;
            for (size_t p = j; p < i; p++) {
                s += l_mat[i * k + p] * l_inv[p * k + j];
            }
            l_inv[i * k + j] = -s * inv_d;
        }
    }

    // Stage 3: Orthonormal basis U = Z * L^{-T}
    for (size_t j = 0; j < k; j++) {
        double *uj = u + j * n_pad;
        for (size_t p = 0; p <= j; p++) {
            double alpha = l_inv[j * k + p];
            const double *zp = z + p * n_pad;
            for (size_t i = 0; i < n_pad; i++) {
                uj[i] += alpha * zp[i];
            }
        }
    }

    // Stage 4: cy, cx, and fused P_diag, Py, Px
    double cy2 = 0.0, cxcy = 0.0, cx2 = 0.0;
    for (size_t c = 0; c < k; c++) {
        const double *uc = u + c * n_pad;
        double cyk = dot_vec(uc, y, n_pad);
        double cxk = dot_vec(uc, x, n_pad);
        cy[c] = cyk;
        cx[c] = cxk;
        cy2 += cyk * cyk;
        cxcy += cxk * cyk;
        cx2 += cxk * cxk;
        for (size_t i = 0; i < n_pad; i++) {
            double uij = uc[i];
            p_diag[i] += uij * uij;
            py[i] += cyk * uij;
            px[i] += cxk * uij;
        }
    }

    // Stage 5: Fused Jackknife & cross-fit vector pass
    double yy = 0.0, xy = 0.0, xx = 0.0;
    double dyy = 0.0, dxy = 0.0, dxx = 0.0;
    double j1_num = 0.0, j1_den = 0.0, max_lev = 0.0;
    double d00 = 0.0, d01 = 0.0, d11 = 0.0, d02 = 0.0, d12 = 0.0, d22 = 0.0;
    for (size_t i = 0; i < n_pad; i++) {
        double yi = y[i], xi = x[i], pii = p_diag[i], pyi = py[i], pxi = px[i];
        yy += yi * yi;
        xy += xi * yi;
        xx += xi * xi;
        if (pii > max_lev) max_lev = pii;
        dyy += pii * yi * yi;
        dxy += pii * xi * yi;
        dxx += pii * xi * xi;
        double m_ii = 1.0 - pii;
        double inv_m = (m_ii > LEV_EPS) ? (1.0 / m_ii) : 0.0;
        double x_j1 = (pxi - pii * xi) * inv_m;
        j1_num += x_j1 * yi;
        j1_den += x_j1 * xi;
        double myi = yi - pyi;
        double mxi = xi - pxi;
        double a0 = yi * myi * inv_m;
        double a1 = (yi * mxi + xi * myi) * inv_m;
        double a2 = xi * mxi * inv_m;
        w0[i] = a0;
        w1[i] = a1;
        w2[i] = a2;
        double p2 = pii * pii;
        d00 += p2 * a0 * a0;
        d01 += p2 * a0 * a1;
        d11 += p2 * a1 * a1;
        d02 += p2 * a0 * a2;
        d12 += p2 * a1 * a2;
        d22 += p2 * a2 * a2;
    }

    // Stage 6: Fused triple weighted Gram Frobenius inner products
    double f00 = 0.0, f01 = 0.0, f11 = 0.0, f02 = 0.0, f12 = 0.0, f22 = 0.0;
    for (size_t r = 0; r < k; r++) {
        const double *ur = u + r * n_pad;
        for (size_t s = r; s < k; s++) {
            const double *us = u + s * n_pad;
            double t0 = 0.0, t1 = 0.0, t2 = 0.0;
#pragma clang loop vectorize(enable) interleave_count(4)
            for (size_t i = 0; i < n_pad; i++) {
                double p = ur[i] * us[i];
                t0 += p * w0[i];
                t1 += p * w1[i];
                t2 += p * w2[i];
            }
            double mult = (r == s) ? 1.0 : 2.0;
            f00 += mult * t0 * t0;
            f01 += mult * t0 * t1;
            f11 += mult * t1 * t1;
            f02 += mult * t0 * t2;
            f12 += mult * t1 * t2;
            f22 += mult * t2 * t2;
        }
    }

    // Stage 7: Estimators, F_JK, quartic AR, and CSHNW SEs
    double q_yy = cy2 - dyy;
    double q_xy = cxcy - dxy;
    double q_xx = cx2 - dxx;

    double a_q = yy * xx - xy * xy;
    double b_q = -(yy * q_xx + xx * q_yy - 2.0 * xy * q_xy);
    double c_q = q_yy * q_xx - q_xy * q_xy;
    double disc = b_q * b_q - 4.0 * a_q * c_q;
    if (disc < 0.0) disc = 0.0;
    double alpha_tilde = (-b_q - sqrt(disc)) / (2.0 * a_q);

    double h_hlim = q_xx - alpha_tilde * xx;
    double beta_hlim = (q_xy - alpha_tilde * xy) / h_hlim;

    double adj = (1.0 - alpha_tilde) * fuller_c / (double)n;
    double alpha_hat = (alpha_tilde - adj) / (1.0 - adj);
    double h_hful = q_xx - alpha_hat * xx;
    double beta_hful = (q_xy - alpha_hat * xy) / h_hful;

    double k_f = (double)k;
    double inv_sqk = 1.0 / sqrt(k_f);
    double scale = 2.0 / k_f;

    double s00 = f00 - d00, s01 = f01 - d01, s11 = f11 - d11;
    double s02 = f02 - d02, s12 = f12 - d12, s22 = f22 - d22;

    double phi_c0 = scale * s00;
    double phi_c1 = -2.0 * scale * s01;
    double phi_c2 = scale * (s11 + 2.0 * s02);
    double phi_c3 = -2.0 * scale * s12;
    double phi_c4 = scale * s22;
    double ups_hat = phi_c4;
    double f_jk = q_xx / sqrt(k_f * ups_hat);

    double se_hlim = compute_cshnw_se(y, x, u, p_diag, beta_hlim, h_hlim, n_pad, k, err, x_perp, px_perp, w_cross);
    double se_hful = compute_cshnw_se(y, x, u, p_diag, beta_hful, h_hful, n_pad, k, err, x_perp, px_perp, w_cross);

    uint64_t elapsed_ns = now_ns() - t0;

    double out_vals[24] = {
        xy / xx,
        cxcy / cx2,
        j1_num / j1_den,
        q_xy / q_xx,
        beta_hlim,
        beta_hful,
        alpha_tilde,
        alpha_hat,
        f_jk,
        ups_hat,
        q_yy,
        q_xy,
        q_xx,
        q_yy * inv_sqk,
        -2.0 * q_xy * inv_sqk,
        q_xx * inv_sqk,
        phi_c0,
        phi_c1,
        phi_c2,
        phi_c3,
        phi_c4,
        max_lev,
        se_hlim,
        se_hful,
    };

    int fd_out = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd_out < 0) return 7;
    if (write(fd_out, &elapsed_ns, sizeof(uint64_t)) != sizeof(uint64_t)) return 8;
    if (write(fd_out, out_vals, sizeof(out_vals)) != sizeof(out_vals)) return 8;
    close(fd_out);

    munmap(in_map, in_size);
    free(u); free(g); free(l_mat); free(l_inv);
    free(cy); free(cx); free(p_diag); free(py); free(px);
    free(w0); free(w1); free(w2); free(err); free(x_perp); free(px_perp); free(w_cross);
    return 0;
}

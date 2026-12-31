# manyiv-silicon

Apple Silicon ARM64+NEON Mach-O kernel, zero-dependency portable Rust crate, and Python/CLI library for **many-weak-instrument and heteroskedasticity-robust instrumental variable econometrics** without materializing $N \times N$ projection matrices.

Designed for empirical microeconomics workloads — judge/examiner leniency designs, interacted shift-share IVs, and saturated fixed-effect interaction instruments — where $K/N \not\to 0$, errors are heteroskedastic, and existing packages (R `ManyIV`, Stata `jive` / `ujive` / `manyweakiv` / `ivlasso`) either materialize dense $N \times N$ matrices or slow down severely at $N > 100{,}000$.

---

## Implemented Methods

All estimators avoid dense $N \times N$ projection matrices $P = Z(Z'Z)^{-1}Z'$ by factoring an orthonormal basis $U = Z L^{-T} \in \mathbb{R}^{N \times K}$ (with rank-revealing QR fallback) and using two exact $O(N K^2)$ identities:

- Off-diagonal projection quadratic form ($\breve{P} = P - \operatorname{diag}(P)$):
  $$a'\breve{P}b = (U'a)'(U'b) - \sum_{i=1}^N P_{ii} a_i b_i, \qquad P_{ii} = \|u_i\|_2^2$$
- Off-diagonal squared-projection quadratic form (for many-IV HC variances, $F_{JK}$, and Jackknife AR):
  $$\sum_{i \neq j} P_{ij}^2 w_i z_j = \big\langle U'\operatorname{diag}(w)U,\; U'\operatorname{diag}(z)U \big\rangle_F - \sum_{i=1}^N P_{ii}^2 w_i z_i$$

| Estimator / Test | Citation | Implementation Highlights |
|---|---|---|
| **JIVE1 & JIVE2** | Angrist, Imbens & Krueger (1999, *JAE*) | Leave-one-out fitted values $\hat{x}_{i,\text{JIVE1}} = \frac{(P_{ZW}x)_i - P_{ZW,ii}x_i}{1 - P_{ZW,ii}}$ via orthogonal decomposition $P_{ZW} = P_W + P_{\tilde{Z}}$; leverage-1 guard; EHW & CSHNW SEs. |
| **IJIVE** | Ackerberg & Devereux (2009, *REStat*) | JIVE1 after partialling out covariates/HDFE ($M_W y, M_W x, M_W Z$). |
| **UJIVE** | Kolesár (2013, *JoE*) | Unbiased under **both** many instruments ($K/N \not\to 0$) and many covariates/FE ($L/N \not\to 0$): $\hat{\beta}_{\text{UJIVE}} = \frac{x'(A_{ZW}-A_W)y}{x'(A_{ZW}-A_W)x}$, algebraically invariant to $W\gamma$ with exact $P_{F,ii} = 1/n_{g(i)}$ for 1-way HDFE. |
| **HLIM & HFUL** | Chao, Swanson, Hausman, Newey & Woutersen (2012, *QE*) | Minimum generalized eigenvalue $\tilde{\alpha}$ of $(H_1, H_0)$ with $H_1 = \tilde{Y}'\breve{P}\tilde{Y}$, Fuller adjustment $\hat{\alpha} = \frac{\tilde{\alpha} - (1-\tilde{\alpha})C/N}{1 - (1-\tilde{\alpha})C/N}$, and exact $O(NK^2)$ CSHNW many-IV heteroskedasticity-robust variance. |
| **Jackknife Pre-test $F_{JK}$** | Mikusheva & Sun (2022, *REStud*) | $F_{JK} = Q_{xx} / \sqrt{K \widehat{\Upsilon}}$ with cross-fit variance $\widehat{\Upsilon} = \frac{2}{K}\sum_{i \neq j} P_{ij}^2 w_{2,i} w_{2,j}$, $w_{2,i} = \frac{\tilde{x}_i (M\tilde{x})_i}{1-P_{ii}}$ and 5% size-distortion cutoff $4.14$. |
| **Exact Jackknife AR Inversion** | Mikusheva & Sun (2022, *REStud*) | Exploits $w(\beta_0) = w_0 - \beta_0 w_1 + \beta_0^2 w_2$ to reduce $\widehat{\Phi}_{CF}(\beta_0)$ to an **exact degree-4 polynomial** from one fused triple weighted-Gram pass; solves $Q(\beta_0)^2 = z^2 \widehat{\Phi}_{CF}(\beta_0)$ analytically with zero grid discretization (returns both one-sided and two-sided confidence sets across `bounded`, `disjoint_unbounded`, `unbounded_all`, and `empty` topologies). |
| **Lasso-IV & Post-Lasso-IV** | Belloni, Chen, Chernozhukov & Hansen (2012, *Econometrica*) | Supports $K \gg N$ via active-set cyclic coordinate descent with exact BCCH theoretical penalty $\lambda = 2c\sqrt{N}\Phi^{-1}(1 - \gamma/(2K))$ and iterated heteroskedastic loadings $\hat{\psi}_j^{(t)}$. |
| **Jackknife Ridge-IV** | Chamberlain-Imbens (2004) / Carrasco (2012) | Dense-signal complement: $O(K^3)$ spectral LOO-PRESS selection of $\lambda^*$ with own-observation bias removed via $P_{\lambda^*,ii}$. |
| **Sparse Multi-Way HDFE** | Rust `src/hdfe.rs` & Python `absorb_hdfe_numpy` | Exact 1-way demeaning in $O(N)$ (with closed-form $P_{F,ii} = 1/n_{g(i)}$) and multi-way Jacobi-preconditioned Conjugate Gradient on $(D'D)\alpha = D'v$ with exact 2-way connected-components DoF. |

---

## Architecture

1. **Standalone Apple Silicon ARM64+NEON Mach-O Executable (`manyiv_silicon/aarch64_asm.py`, `manyiv_silicon/macho_emitter.py`)**:
   - Directly emits a 34.7 KB ad-hoc signed (`codesign -s -`) 64-bit ARM64 Mach-O binary (`build/manyiv_neon_kernel`) with zero third-party runtime dependencies and zero libc calls (raw Darwin `svc #0x80` syscalls for `open`/`read`/`write`/`close`/`mmap`/`munmap` and user-space `mrs cntvct_el0` nanosecond timing).
   - Hand-assembled **L1D-cache-tiled (`TILE_SIZE = 1024`, 8 KB/col)** and **4-column / 2×3 register-blocked NEON FP64 SIMD** micro-kernels (`59 fmla.2d`, `18 ld1.2d`, `8 st1.2d`, `27 fmul.2d`, `32 faddp.2d`, `16 fadd.2d`, `7 fsub.2d`, `7 dup.2d`, `fdiv.2d`, `fcmgt.2d`).
2. **Portable Zero-Dependency Rust Crate (`src/`)**:
   - Pure Rust (`[dependencies]` empty) library and `manyiv-cli` binary implementing sparse multi-way HDFE absorption, all estimators, exact quartic AR inversion, BCCH Lasso-IV, and LOO-optimal Ridge-JK-IV.
3. **Clang `-O3` C Reference (`benchmarks/reference.c`) & NumPy/SciPy Reference (`manyiv_silicon/engine.py`)**:
   - Four-way numerical parity verified to $< 1.3 \times 10^{-14}$ relative error with identical SHA-256 output checksums.

---

## Measured Benchmarks

All timings are same-host medians across 9 runs (7 runs for HDFE full suite) from [`benchmarks/results.json`](benchmarks/results.json) on **Apple M4** (`Darwin 25.6.0 arm64`, Apple clang 21.0.0, `rustc 1.101.0`, Python 3.13.3, NumPy 2.2.6 / SciPy 1.15.3 with Apple Accelerate BLAS).

### Core Many-IV Zero-$(N \times N)$ Pipeline (Gram + Cholesky + $P_{ii}$ + OLS/2SLS/JIVE1/JIVE2/HLIM/HFUL + CSHNW SEs + $F_{JK}$ + Exact Quartic AR Coefficients)

| Workload | ARM64+NEON Mach-O (kernel) | Clang `-O3` C (kernel) | Rust `--release` (kernel) | NumPy / SciPy (Accelerate) | Speedup vs C / Rust / NumPy | Dense $N \times N$ Avoided (RAM used) | Max Rel Err (4-way) | SHA-256 (16 hex) |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `N=5,000, K=24` | **1.162 ms** | 4.132 ms | 6.000 ms | 2.475 ms | **3.56× / 5.17× / 2.13×** | 0.186 GB (1.37 MB) | `2.21e-15` | `3fc15d6d7b7f72da` |
| `N=25,000, K=32` | **9.725 ms** | 36.205 ms | 51.726 ms | 10.974 ms | **3.72× / 5.32× / 1.13×** | 4.657 GB (8.39 MB) | `1.26e-14` | `f912a637e7771d35` |
| `N=100,000, K=40` | **61.128 ms** | 221.231 ms | 323.715 ms | 70.396 ms | **3.62× / 5.30× / 1.15×** | **74.506 GB** (39.67 MB) | `9.12e-15` | `3b33d5ec71618443` |

*(End-to-end subprocess latency for the standalone Mach-O binary including file `mmap` I/O is 3.662 ms at `N=5k`, 13.010 ms at `N=25k`, and 66.095 ms at `N=100k`.)*

### Sparse 2-Way HDFE + Full Suite (`N=30,000`, 600 × 150 FE = 749 DoF, `K=20`, JIVE/IJIVE/HLIM/HFUL/$F_{JK}$/$AR_{JK}$/BCCH Lasso-IV/Ridge-JK-IV)

| Backend | Median E2E Time (7 runs) | Ratio vs NumPy/SciPy | Parity vs NumPy (`HFUL` / `F_JK` / `Post-Lasso`) |
|---|---:|---:|---|
| Rust `--release` (`manyiv-cli full-json`, subprocess E2E) | 79.580 ms | 0.90× | `3.78e-15` / `1.36e-12` / `6.66e-16` |
| NumPy / SciPy (in-process, Accelerate BLAS) | 71.371 ms | 1.00× | reference |

---

## Usage

### Local Build & Verification

```bash
./scripts/verify.sh
```

Runs all 6 local verification gates: zero hosted CI check, `cargo test --release` + `manyiv-cli` build, Clang `-O3` C build, Mach-O ARM64+NEON emission + `codesign` + `otool` inspection, full `pytest` suite (explicit $N \times N$ oracle, Monte Carlo unbiasedness, HDFE, Mach-O parity), and 9-run median benchmark regeneration into `benchmarks/results.json`.

### Python API

```python
import numpy as np
from manyiv_silicon import fit_manyiv, run_neon_kernel

# Full suite with dense covariates and/or multi-way sparse HDFE
fit = fit_manyiv(
    y, x, Z,
    w=W,                     # optional dense controls
    fe_groups=[court, year], # optional multi-way categorical fixed effects
    fuller_c=1.0,
    alpha=0.05,
    backend="rust",          # "neon" (partialled-out core), "rust", or "numpy"
)

print(fit.ujive.beta, fit.ujive.se)
print(fit.hful.beta, fit.hful.se)
print(f"F_JK = {fit.f_jk.f_jk:.2f} (strong={fit.f_jk.strong_for_jive_wald})")
print("AR_JK 95% 1-sided CS:", fit.ar_jk.cs_one_sided.topology, fit.ar_jk.cs_one_sided.intervals)
print("Post-Lasso-IV:", fit.lasso_iv.beta_post_lasso, "selected:", fit.lasso_iv.selected_indices)
print("Ridge-JK-IV:", fit.ridge_iv.beta_ridge_jk, "lambda*:", fit.ridge_iv.lambda_opt)

# Direct Apple Silicon ARM64+NEON Mach-O kernel invocation
neon = run_neon_kernel(y_tilde, x_tilde, Z_tilde, fuller_c=1.0)
print(f"NEON kernel: {neon.elapsed_ns / 1e6:.3f} ms, HFUL={neon.hful:.5f}, F_JK={neon.f_jk:.2f}")
```

### CLI

```bash
# Emit and inspect the standalone ARM64+NEON Mach-O executable
python3 -m manyiv_silicon.cli emit --out build/manyiv_neon_kernel
python3 -m manyiv_silicon.cli inspect --bin build/manyiv_neon_kernel

# Run synthetic heteroskedastic many-IV demo
python3 -m manyiv_silicon.cli demo -n 10000 -k 40 --backend neon
```

### Rust Crate

```rust
use manyiv_silicon::{
    bcch_lasso_iv, fit_all_core, jackknife_ar_inversion, mikusheva_sun_f_jk,
    ridge_jackknife_iv, ColMat, HdfeConfig, HfulConfig, LassoIvConfig,
};
```

---

## Honest Limitations

1. **Scalar endogenous regressor**: Current estimators (`JIVE1/2`, `IJIVE`, `UJIVE`, `HLIM/HFUL`, `F_JK`, `AR_JK`, `Lasso-IV`, `Ridge-JK-IV`) target the single endogenous treatment case ($G = 1$), which covers judge leniency, shift-share, and standard empirical micro designs. Multi-endogenous ($G > 1$) support is not yet implemented.
2. **Multi-way FE leverage diagonals for UJIVE**: Exact closed-form $P_{F,ii} = 1/n_{g(i)}$ is used for 1-way HDFE (and combined with exact dense $P_{W,ii}$ via orthogonal decomposition). For $M \ge 2$ multi-way HDFE, exact $P_{F,ii}$ is not closed-form without Hutchinson/Johnson-Lindenstrauss leverage sketching; `fit_ujive` cleanly falls back to `IJIVE` on the HDFE-absorbed residuals.
3. **ARM64+NEON Mach-O scope & portability**: The emitted Mach-O binary (`build/manyiv_neon_kernel`) targets Apple Silicon macOS (`arm64-apple-darwin`) and assumes full-rank, already partialled-out $(y, x, Z)$ (Cholesky path). Collinear instruments, dense covariates, multi-way HDFE, Lasso-IV, and Ridge-IV run on the portable zero-dependency Rust crate (Linux/macOS/Windows) or NumPy/SciPy.
4. **Mikusheva-Sun (2022) small-block denominator term**: The exact $O(NK^2)$ quartic reduction uses $\widehat{\Phi}_{CF}(\beta_0) = \frac{2}{K} \sum_{i \neq j} P_{ij}^2 \frac{e_i(Me)_i}{M_{ii}} \frac{e_j(Me)_j}{M_{jj}}$ rather than the $O(N^2)$ pair-specific denominator $M_{ii} M_{jj} + M_{ij}^2$; these agree asymptotically whenever $\max_{i \neq j} P_{ij}^2 \to 0$, and can differ if instruments partition observations into tiny blocks of size 2–3.
5. **Independent observations**: Variance estimators are heteroskedasticity-robust (EHW / CSHNW 2012 / cross-fit) assuming independent observations; cluster-level jackknife (CJIVE) is not yet implemented.

---

## License

MIT — see [LICENSE](LICENSE).

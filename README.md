# manyiv-silicon

Estimate scalar instrumental-variable models from CSV, JSON or arrays. Python and Rust handle controls and fixed effects. A standalone ARM64 Mach-O kernel runs the dense, full-rank core on Apple Silicon. The estimators use tall bases and leverage diagonals instead of storing an observation-by-observation projection.

## 401(k) participation and net financial assets

The [1991 SIPP extract](data/MANIFEST.md) contains 9,915 observations. The outcome is net financial assets (`net_tfa`) in dollars and the treatment is participation (`p401`). The baseline instrument is eligibility (`e401`). The second specification interacts eligibility with each observed two-year age bin, defined by integer division of age by two. Both include an intercept and linear controls for `age inc educ fsize marr twoearn db pira hown`. Neither uses survey weights.

| Statistic | Eligibility | Eligibility × age bin |
|---|---:|---:|
| Excluded instruments | 1 | 21 |
| OLS | $11,600.89 | $11,600.89 |
| 2SLS | $8,502.32 | $8,691.14 |
| JIVE1 | $8,503.81 | $8,671.24 |
| JIVE2 | $8,488.79 | $8,615.88 |
| IJIVE | $8,501.88 | $8,668.71 |
| UJIVE | $8,502.31 | $8,664.75 |
| HLIM | $8,503.38 | $8,651.34 |
| HFUL | $8,503.93 | $8,651.88 |
| Post-Lasso IV | $8,502.32 | $8,691.14 |
| Jackknife ridge IV | $8,501.88 | $8,656.44 |
| 2SLS HC1 SE | $2,193.75 | $2,199.09 |
| Jackknife F | 5,335.06 | 763.01 |
| 95% set, upper-tail AR | $4,549.20 to $12,454.67 | Empty |

The expanded specification has a strong measured first stage and an **empty jackknife AR set**. Every proposed common coefficient is rejected by this test at the stated level. The quartic has no real boundary roots. This is a reason to investigate the common-effect restriction, instrument validity and test calibration before interpreting any coefficient causally. The single-instrument column is a sensitivity comparison. Many-instrument normal approximations have limited justification with one instrument.

The [reproduction harness](benchmarks/run_benchmarks.py) fits the original design with controls, scales assets by 100,000 for computation, converts coefficients and interval endpoints back to dollars, and checks 2SLS against two unrestricted least-squares stages. The AR sets use the pair-specific variance. The speed comparison below uses a different, explicitly residualized input and the factorized variance.

## Usage

From the repository root with Python 3.10+ and uv, run the baseline specification.

```sh
uv run --with numpy --with scipy python -m manyiv_silicon.cli fit data/sipp1991_401k.csv \
  --y net_tfa --x p401 --z e401 --controls age inc educ fsize marr twoearn db pira hown \
  --method HC1 --variance-mode exact
```

The file interface adds an intercept unless given `--no-intercept`. It accepts CSV or a JSON array of records, optionally gzipped. It drops rows missing a selected field value (blank, null, NA, N/A, NaN or a dot), reports the number dropped and excluded rank loss, and rejects missing columns and infinite values. Undefined statistics serialize as null and unbounded endpoints as the strings `"-inf"` and `"inf"`.

```python
from manyiv_silicon import fit_file

report = fit_file(
    "data/sipp1991_401k.csv", y="net_tfa", x="p401", z=["e401"],
    controls="age inc educ fsize marr twoearn db pira hown".split(),
    method="HC3", variance_mode="exact",
)
print(report["fit"]["tsls"]["beta"], report["covariance"]["standard_errors"]["tsls"])
```

For arrays call `fit_manyiv(y, x, z, w=controls, fe_groups=[firm, year])`. Supply the intercept in the control matrix if needed. The default backend is NumPy. Build Rust with `cargo build --release` before selecting `backend="rust"`. On Apple Silicon use `python -m manyiv_silicon.cli emit` and `python -m manyiv_silicon.cli inspect`. The high-level NEON path falls back to NumPy for controls, fixed effects, unit leverage or ill-conditioned instruments. Check `fit.backend` for the path used.

### Inference and numerical limits

- The suite includes OLS, 2SLS, JIVE1/2, IJIVE, UJIVE, minimum-eigenvalue HLIM and Fuller-adjusted HFUL, heteroskedastic Lasso and post-Lasso IV, and jackknife ridge with leave-one-out PRESS tuning. For more instruments than rows use `bcch_lasso_iv_numpy` directly. The combined fit requires positive residual degrees of freedom.
- Cholesky is checked for orthogonality. Rank loss triggers column-pivoted QR in SciPy or pivoted reorthogonalization in Rust. One-way leverage uses group counts. Two-way leverage uses a sparse factorization in Python and one iterative contrast solve per non-reference level of the smaller dimension in Rust. Many levels can make either expensive. The Python full fit supports up to two FE dimensions. For higher dimensions use the absorption functions separately.
- `iv_inference` and the report's `covariance` section provide **OLS and 2SLS** standard errors. HC0 uses structural residuals, HC1 adjusts residual degrees of freedom, and HC2/HC3 use projected-design leverage. CRV1 includes finite-cluster and degrees-of-freedom corrections. CRV2/CRV3 use inverse square root and inverse cluster residual blocks of the projected design, respectively, with a (G−1)/G factor for CRV3. Specify one `--cluster` field. These are fixed-projected-design corrections. HAC uses Bartlett weights and `--lags` in retained row order. The pairs bootstrap refits both stages using `--draws` and `--seed`. Singular adjustments stop the fit.
- The separate estimator summaries retain their own standard errors and 95% Wald intervals. The many-IV variance implementation floors the variance numerator at 10% of its first term. Treat these Wald results as diagnostics under weak identification. Cluster jackknife inference and multiple endogenous regressors are unsupported.
- For the [Mikusheva–Sun test](https://arxiv.org/abs/2004.12445), let P be the residualized instrument projection and M = I − P. NumPy `variance_mode="exact"` includes the denominator MᵢᵢMⱼⱼ + Mᵢⱼ². It streams triangular tiles in O(N²K) time and rejects unit leverage. The default `factorized` mode drops the second term for O(NK²) time and O(NK + K²) space. This can matter with small groups. Both modes invert the selected quartic numerically without a grid. The exact option retains the full variance expression. Coverage remains asymptotic. Partialling out controls does not implement a separate many-control weak-IV test.

## Same-host benchmarks

2026-12-31 · Apple M4 · 16 GiB · macOS-26.7.5-arm64-arm-64bit · Apple clang version 21.0.0 (clang-2100.3.34.2) · rustc 1.101.0 · Python 3.12.13 · NumPy 2.6.0 · SciPy 1.18.1 · R 4.6.2 · StataNow 19.5 SE

| Workload | N | K | Engine | Compute ms | Wall ms | Max abs. error |
|---|---:|---:|---|---:|---:|---:|
| SIPP | 9,915 | 21 | **NEON** | 1.800 | 5.164 | 4.547e-13 |
| SIPP | 9,915 | 21 | Clang | 2.918 | 5.744 | 5.684e-13 |
| SIPP | 9,915 | 21 | Rust | 9.514 | 12.921 | 4.547e-13 |
| SIPP | 9,915 | 21 | NumPy/SciPy | 3.695 | 399.582 | Reference |
| SIPP | 9,915 | 21 | Base R | 28.000 | 115.175 | 6.821e-13 |
| SIPP | 9,915 | 21 | Stata Mata | 11.000 | 113.431 | 2.728e-12 |
| SIPP | 9,915 | 21 | Stata ivregress (2SLS only) | 82.000 | 133.046 | 4.163e-16 |
| French | 329,427 | 24 | **NEON** | 78.247 | 82.779 | 1.990e-13 |
| French | 329,427 | 24 | Clang | 128.789 | 133.358 | 1.847e-13 |
| French | 329,427 | 24 | Rust | 408.166 | 427.934 | 3.411e-13 |
| French | 329,427 | 24 | NumPy/SciPy | 163.128 | 564.611 | Reference |
| French | 329,427 | 24 | Base R | 337.000 | 480.265 | 9.198e-13 |
| French | 329,427 | 24 | Stata Mata | 356.000 | 558.782 | 3.268e-13 |
| French | 329,427 | 24 | Stata ivregress (2SLS only) | 869.000 | 1001.623 | 9.659e-15 |

The timing columns are **compute / wall** in milliseconds. Each entry is the median of seven separate process launches after one excluded launch, rotating the engine order. Wall time covers startup, input, computation, output and exit. Input construction and compilation are outside both timers. The [results file](benchmarks/results.json) includes every sample, input hashes, versions, hardware, computed values and absolute errors by field.

- **SIPP** uses the age-interacted design after QR removal of controls. **French** stacks all 49 industry portfolios from the [daily return file](data/MANIFEST.md). Within each industry the outcome is today's decimal return, the regressor is yesterday's trading-day return and instruments are lags 2 through 25. The first 25 dates are lost per industry. This is a computational stress design with overlapping windows. It supplies no claim about exogeneity or return predictability.
- NEON, Clang, Rust, Python, base R and Stata Mata return the same 24 fields. These include six slopes, two eigenvalue parameters, the jackknife pre-test and its variance, three quadratic forms, eight AR coefficients, maximum leverage and two many-IV SEs. The table reports maximum absolute error versus Python across those fields. All must be within 1e-10. Rust and Python also perform ancillary inference including interval inversion. The timed kernels exclude Lasso, ridge and FE absorption.
- [Clang C](benchmarks/reference.c) uses `-O3 -mcpu=native` with vectorized reductions. The [Mach-O emitter](manyiv_silicon/macho_emitter.py) pairs triangular updates and keeps SIMD accumulators in registers. The native binaries and R read the same padded binary input as Python. Stata reads equivalent double-precision DTA data. Both [Mata](benchmarks/bench_mata.do) and [ivregress](benchmarks/bench_stata.do) use Stata timer 1. The built-in command estimates **2SLS only**, so its error covers one slope. [Base R](benchmarks/bench.R) and Mata implement the formulas independently. No timing is attributed to R ManyIV or community Stata packages.

## Local verification

Run `./scripts/verify.sh` on the benchmark Mac with Xcode command-line tools, Rust, Rscript, licensed StataNow SE and the scientific Python environment. Set `PYTHON` for NumPy/SciPy/pytest and `BENCH_PYTHON` for Python 3.12 with NumPy/SciPy/pandas. The script checks repository hygiene and dataset hashes, builds and runs the native and Python suites, inspects the signed kernel and regenerates the benchmark JSON. Timing varies by host and load. No hosted workflows are used.

[Codebase ledger](docs/CODEBASE_LEDGER.md) · [MIT license for code](LICENSE)

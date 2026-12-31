# manyiv-silicon codebase ledger

## Architecture and conventions, verified 2026-12-31

| Surface | Owner and contract |
|---|---|
| Array API | [engine.py](../manyiv_silicon/engine.py) fits one endogenous regressor. Arrays have no implicit intercept. The returned backend records fallback. Cholesky has an orthogonality check and pivoted QR fallback. |
| File API | [empirical.py](../manyiv_silicon/empirical.py) and [cli.py](../manyiv_silicon/cli.py) use a common complete-case sample. The default intercept counts toward residual degrees of freedom. Selected SEs are reported separately from estimator summaries. |
| Portable core | [linalg.rs](../src/linalg.rs) stores columns contiguously. [estimators.rs](../src/estimators.rs) uses the instrument basis after partialling out controls. [hdfe.rs](../src/hdfe.rs) absorbs FE by demeaning or preconditioned conjugate gradient. [lasso_iv.rs](../src/lasso_iv.rs) provides heteroskedastic Lasso and ridge PRESS. |
| Inference | [inference.rs](../src/inference.rs) and Python use ascending powers for Q and variance coefficients. The default factorization uses weighted Gram products. Python exact mode includes squared off-diagonal terms in the denominator. Both invert a quartic, subject to positive estimated variance. |
| Native IPC | [Rust CLI](../src/bin/manyiv_cli.rs) accepts MANYIV01 for the core and MANYIV02 for full JSON output. [neon_kernel.py](../manyiv_silicon/neon_kernel.py) pads the core columns to multiples of eight. The 200-byte output holds elapsed nanoseconds followed by 24 little-endian doubles. Binary IPC assumes trusted, complete files. |
| Apple Silicon | [aarch64_asm.py](../manyiv_silicon/aarch64_asm.py) encodes instructions and [macho_emitter.py](../manyiv_silicon/macho_emitter.py) emits the signed executable. The triangular update consumes two input columns per destination load/store, with a single-column tail. CNTFRQ_EL0 converts virtual counter ticks to nanoseconds. |
| Data | [Manifest](../data/MANIFEST.md) records staged and upstream hashes. SIPP assets are in dollars. The benchmark divides the outcome by 100,000. The French CSV already contains fractional returns. Lag windows stay within industries. |

## Findings and fixes, 2026-12-31

- The previous benchmark used generated arrays and mixed in-process timings with process launches. [The current harness](../benchmarks/run_benchmarks.py) runs separate processes, rotates order, uses blocking waits and preserves seven compute/wall samples per engine after warmup. The C loops explicitly request vectorized reductions. No synthetic timings survive in [results.json](../benchmarks/results.json).
- Two-way UJIVE previously reused IJIVE. Python now factors the sparse dummy cross-product after dropping one reference per connected component. Rust solves contrasts on the smaller partition and accumulates the leverage diagonal. On a 630-row SIPP subsample, including disconnected partitions, both agreed with explicit dummy UJIVE to within 3e-14. The NEON wrapper now applies the asymmetric leave-out operator to the outcome for UJIVE.
- The fast variance omits a pair term. On the same subsample the optional triangular sweep matched explicit pair sums within 1.2e-15 absolute error at three coefficient values. It uses bounded tiles but quadratic time.
- Rust discarded leading terms based on the largest coefficient, changing AR topology when SIPP assets were expressed in dollars. Derivative isolation and bisection now replace Durand–Kerner. The empirical gate compares both factorized confidence sets between Rust dollars and Python scaled units. It also checks unrestricted 2SLS and the exact-mode interval boundaries or empty-set polynomial signs.
- The Rust JSON bridge now transmits actual singleton counts, Lasso coefficients and iterations, penalty-estimator p-values and ridge PRESS. CSV and JSON complete-case runs agreed after dropping one missing value and detecting one redundant instrument. OLS HC0–HC3, Bartlett HAC and CRV1 matched statsmodels within 1e-10 relative tolerance on SIPP.

## Local verification, 2026-12-31

[verify.sh](../scripts/verify.sh) checks for hosted workflows, tracked runner artifacts, input sizes and hashes. The release suite passed five Rust tests and twelve Python tests. The signed 34,736-byte Mach-O contains 67 vector FMLA instructions. Disassembly shows no stack references in the inner SIMD loops. See [README](../README.md) for the measured medians and maximum errors on each input.

## Open limitations, 2026-12-31

- **High, interpretation.** The 21-instrument SIPP specification has an empty upper-tail 95% AR confidence set. The measured first-stage statistic cannot establish exclusion or constant treatment effects. The return panel is a stress workload only.
- **Medium, inference.** HC, cluster, HAC and pairs bootstrap options cover OLS and 2SLS. CRV2 and CRV3 use projected-design adjustments. The many-IV Wald variance floor and factorized pre-test are numerical conventions. Many-control and cluster jackknife inference remain outside the verified scope.
- **Medium, scale.** Exact pair variance is quadratic in observations. Sparse LU fill-in and repeated Rust contrast solves may be expensive on high-cardinality panels. Use the full fit with at most two FE dimensions. Higher-way absorption has an upper-bound degrees-of-freedom count.
- **Medium, comparison scope.** Stata ivregress covers only 2SLS. The other Stata comparison uses Mata. Base R and Mata implement the common formulas. No package-specific speed claims were verified for ManyIV, jive, ujive, ivlasso or manyweakiv.

# CODEBASE_LEDGER — `manyiv-silicon`

Concise architectural map, algorithms, verified numerical invariants, and local CI test receipts.

## Module Map

### Portable Zero-Dependency Rust Crate (`src/`)
- [`src/lib.rs`](../src/lib.rs): Public library re-exports and 5 release unit tests (normal CDF/quantile roundtrip, quartic roots, explicit $N \times N$ oracle + UJIVE invariance, 2-way HDFE orthogonality, $K > N$ BCCH Lasso-IV).
- [`src/linalg.rs`](../src/linalg.rs): Column-major `ColMat`, 4x-unrolled `dot` & `weighted_dot`, `gram_matrix`, fused `weighted_gram_triple`, Cholesky + lower-triangular inversion, rank-revealing double-pass MGS QR fallback (`orthonormal_basis`), cyclic Jacobi symmetric eigendecomposition (`sym_eigen_jacobi`), exact 2×2 generalized eigenvalue, Acklam+Halley normal quantile, Durand-Kerner + Newton real polynomial root solver (`poly_real_roots`).
- [`src/hdfe.rs`](../src/hdfe.rs): Sparse multi-way HDFE absorption (`HdfeIndexer`, `absorb_hdfe`, `partial_out_controls`) — 1-way exact $O(N)$ demeaning with exact $P_{F,ii} = 1/n_{g(i)}$, multi-way Jacobi-preconditioned Conjugate Gradient on $(D'D)\alpha = D'v$, exact 2-way Union-Find connected-components DoF, orthogonal dense control projection.
- [`src/estimators.rs`](../src/estimators.rs): `ProjectionBasis` (zero $N \times N$ materialization), OLS, 2SLS, JIVE1, JIVE2, IJIVE, UJIVE (Kolesár 2013), HLIM & HFUL (Chao et al. 2012), and exact $O(NK^2)$ CSHNW (2012) many-IV HC variance (`cshnw_variance`).
- [`src/inference.rs`](../src/inference.rs): Mikusheva & Sun (2022) jackknife pre-test $F_{JK}$ (`mikusheva_sun_f_jk`, 4.14 cutoff) and exact degree-4 polynomial Jackknife AR confidence set inversion (`jackknife_ar_inversion`, both one-sided and two-sided, 4 topologies).
- [`src/lasso_iv.rs`](../src/lasso_iv.rs): Belloni, Chen, Chernozhukov & Hansen (2012) active-set cyclic coordinate descent heteroskedastic Lasso-IV & Post-Lasso-IV (`bcch_lasso_iv`, supports $K \gg N$) and spectral $O(K^3)$ LOO-PRESS optimal Jackknife Ridge-IV (`ridge_jackknife_iv`).
- [`src/bin/manyiv_cli.rs`](../src/bin/manyiv_cli.rs): Standalone Rust CLI with `bench-bin` (200-byte binary IPC matching NEON/C) and `full-json` (extended `MANYIV02` binary input -> full JSON summary).

### Apple Silicon ARM64+NEON Mach-O Emitter & Python Interface (`manyiv_silicon/`)
- [`manyiv_silicon/aarch64_asm.py`](../manyiv_silicon/aarch64_asm.py): Two-pass label-resolving ARM64 + NEON FP64 instruction encoder (`fmla.2d`, `fadd.2d`, `fsub.2d`, `fmul.2d`, `fdiv.2d`, `faddp.2d`, `fmax.2d`, `fmaxp.2d`, `fcmgt.2d`, `dup.2d`, `ld1.2d`, `st1.2d`, `fmadd`, `fmsub`, `fsqrt`, `mrs cntvct_el0`, `svc #0x80`).
- [`manyiv_silicon/macho_emitter.py`](../manyiv_silicon/macho_emitter.py): Emits standalone 34,736-byte ad-hoc signed (`codesign -s -`) ARM64+NEON Mach-O binary (`build/manyiv_neon_kernel`). Implements L1D-tiled (`TILE_SIZE = 1024`) 4-column blocked Gram (`dot4_neon`), Cholesky + $L^{-1}$, tiled `axpy_neon` orthonormalization, fused leverage/projection pass, branchless NEON jackknife/cross-fit pass, L1D-tiled pre-scaled 2×3 blocked triple weighted Gram (`dot2x3_neon`), closed-form HLIM/HFUL/$F_{JK}$/quartic AR coefficients, and tiled 4-column blocked CSHNW SEs.
- [`manyiv_silicon/neon_kernel.py`](../manyiv_silicon/neon_kernel.py): Binary serialization (`MANYIV01`), 200-byte output parser, `run_neon_kernel`, and `inspect_macho_binary` (`codesign -v`, `otool -L`, `otool -tV`).
- [`manyiv_silicon/engine.py`](../manyiv_silicon/engine.py): Complete NumPy/SciPy reference engine and unified `fit_manyiv(..., backend="neon"|"rust"|"numpy")` API.
- [`manyiv_silicon/cli.py`](../manyiv_silicon/cli.py): `manyiv-silicon` CLI (`emit`, `inspect`, `demo`).

### Benchmarks, Tests & Local CI
- [`benchmarks/reference.c`](../benchmarks/reference.c): Clang `-O3 -mcpu=native` C reference implementing the identical 24-output `MANYIV01` pipeline.
- [`benchmarks/run_benchmarks.py`](../benchmarks/run_benchmarks.py): 9-run median core benchmark + 7-run median 2-way HDFE full-suite benchmark -> [`benchmarks/results.json`](../benchmarks/results.json).
- [`tests/test_macho_neon.py`](../tests/test_macho_neon.py): Mach-O codesign/NEON instruction inspection and 4-way parity (`NEON`, `C -O3`, `Rust`, `NumPy`) across non-multiple-of-8 `N` and `fuller_c`.
- [`tests/test_estimators_parity.py`](../tests/test_estimators_parity.py): Brute-force dense $N \times N$ textbook oracle parity, UJIVE $W\gamma$ shift invariance, weak/irrelevant-IV unbounded AR topology, heteroskedastic many-IV Monte Carlo unbiasedness, $K > N$ BCCH Lasso-IV, and brute-force LOO-PRESS Ridge verification.
- [`tests/test_hdfe_and_edge_cases.py`](../tests/test_hdfe_and_edge_cases.py): 1-way HDFE UJIVE vs explicit dummies, 2-way & 3-way HDFE orthogonality & DoF, rank-deficient $Z$ QR fallback, leverage-1 singleton guard.
- [`scripts/verify.sh`](../scripts/verify.sh): Executable (`set -euo pipefail`) 6-stage local CI pipeline (zero GitHub Actions hosted workflows).

## Verified Invariants

1. **Zero $N \times N$ Materialization**: Peak working memory scales as $O(NK + K^2)$ (39.67 MB vs 74.51 GB dense $N \times N$ at $N=100{,}000, K=40$).
2. **Four-Way Numerical Parity**: ARM64+NEON Mach-O, Clang `-O3` C, Rust `--release`, and NumPy/SciPy agree within $\le 1.26 \times 10^{-14}$ relative error across all 24 core outputs with identical 16-hex SHA-256 checksums (`3fc15d6d7b7f72da`, `f912a637e7771d35`, `3b33d5ec71618443`).
3. **Dense $N \times N$ Oracle Equivalence**: All jackknife quadratic forms, JIVE1/JIVE2/IJIVE/UJIVE, HLIM/HFUL, CSHNW SE, $F_{JK}$, and Jackknife AR $(Q(\beta_0), \widehat{\Phi}_{CF}(\beta_0))$ match brute-force explicit $N \times N$ double sums within $< 10^{-10}$.
4. **UJIVE Exact Covariate Invariance**: Shifting $y \leftarrow y + 5000 W\gamma$ leaves UJIVE, IJIVE, and HFUL invariant within $< 10^{-9}$; 1-way sparse HDFE UJIVE matches explicit dense dummy matrix $W$ within $< 10^{-11}$.
5. **Exact Quartic AR Boundary Roots**: Every finite endpoint $b^*$ of one-sided and two-sided Jackknife AR confidence sets satisfies $|AR_{JK}(b^*) - z| < 10^{-7}$.
6. **Zero Hosted CI**: Verified by `scripts/verify.sh` stage 1 and `~/dotfiles/bin/gh-actions-cost-guard` (no `.github/workflows/*.yml`).

## Test Receipts (2026-12-31, Apple M4 / Darwin 25.6.0 arm64)

- `cargo test --release`: **5 passed, 0 failed** (`0.00s`).
- `clang -O3 -mcpu=native -Wall -Wextra benchmarks/reference.c`: **0 warnings, exit 0**.
- `manyiv-silicon inspect`: `codesign_valid: true`, `has_hardware_timer: true`, `59 fmla.2d`, `18 ld1.2d`, `8 st1.2d`, `27 fmul.2d`, `32 faddp.2d`, `dylibs: ["/usr/lib/libSystem.B.dylib"]`.
- `pytest -v tests/`: **12 passed, 0 failed** (`0.91s`).
- `benchmarks/run_benchmarks.py`: 9-run medians written to `benchmarks/results.json`:
  - `N=5k, K=24`: NEON **1.162 ms** (3.56× vs C, 5.17× vs Rust, 2.13× vs NumPy)
  - `N=25k, K=32`: NEON **9.725 ms** (3.72× vs C, 5.32× vs Rust, 1.13× vs NumPy)
  - `N=100k, K=40`: NEON **61.128 ms** (3.62× vs C, 5.30× vs Rust, 1.15× vs NumPy)
  - 2-way HDFE (`N=30k`, 600×150 FE, `K=20`): Rust subprocess E2E **79.580 ms** vs NumPy in-process 71.371 ms (0.90×, parity `3.78e-15`)

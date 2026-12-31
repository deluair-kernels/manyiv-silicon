"""Same-host 7+ run median benchmark harness for `manyiv-silicon`.

Measures:
  1. Core Many-IV Zero-(N x N) Pipeline across 4 backends:
     - Apple Silicon ARM64 + NEON Mach-O (`build/manyiv_neon_kernel`, internal CNTVCT_EL0 ns & end-to-end)
     - Clang -O3 C Reference (`benchmarks/reference_c`, internal CLOCK_MONOTONIC_RAW ns)
     - Portable Zero-Dependency Rust `--release` (`target/release/manyiv-cli bench-bin`)
     - NumPy / SciPy Reference (`manyiv_silicon.engine.fit_manyiv(include_lasso_ridge=False)`)
     across multiple empirical micro scales (N=5k K=24, N=25k K=32, N=100k K=40).
  2. Sparse 2-Way HDFE Absorption + Full Suite (UJIVE/IJIVE/HLIM/HFUL/F_JK/AR_JK/Lasso/Ridge):
     Rust `--release` vs NumPy/SciPy on N=50,000 with 1,000 x 250 fixed effects and K=24 instruments.

Writes exact measured medians, speedups, numerical parity errors, SHA-256 checksums,
and host/compiler metadata to `benchmarks/results.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
import warnings

import numpy as np
import scipy

warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manyiv_silicon.engine import fit_manyiv
from manyiv_silicon.neon_kernel import (
    ensure_neon_binary,
    inspect_macho_binary,
    parse_core_binary_output,
    write_core_binary_input,
)

C_BIN = ROOT / "benchmarks" / "reference_c"
RUST_BIN = ROOT / "target" / "release" / "manyiv-cli"
RESULTS_PATH = ROOT / "benchmarks" / "results.json"


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def _generate_manyiv_dataset(n: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, k))
    u = rng.standard_normal(n)
    het = np.sqrt(0.5 + np.abs(z[:, 0]))
    v = het * (0.75 * u + 0.66 * rng.standard_normal(n))
    eps = het * (0.80 * u + 0.60 * rng.standard_normal(n))
    pi = np.linspace(0.05, 0.18, k) / np.sqrt(k / 10.0)
    x = z @ pi + v
    y = 1.75 * x + eps
    return y, x, z


def _result_vector(r) -> list[float]:
    return [
        r.ols, r.tsls, r.jive1, r.jive2, r.hlim, r.hful,
        r.alpha_hlim, r.alpha_hful, r.f_jk, r.upsilon_hat,
        r.q_yy, r.q_xy, r.q_xx,
        r.q_coeffs[0], r.q_coeffs[1], r.q_coeffs[2],
        r.phi_coeffs[0], r.phi_coeffs[1], r.phi_coeffs[2], r.phi_coeffs[3], r.phi_coeffs[4],
        r.max_leverage, r.se_hlim, r.se_hful,
    ]


def _numpy_result_vector(fit) -> list[float]:
    return [
        fit.ols.beta, fit.tsls.beta, fit.jive1.beta, fit.jive2.beta,
        fit.hlim.beta, fit.hful.beta,
        fit.hlim.aux_alpha, fit.hful.aux_alpha,
        fit.f_jk.f_jk, fit.f_jk.upsilon_hat,
        fit.ar_jk.q_coeffs[0] * np.sqrt(fit.k_eff),
        -0.5 * fit.ar_jk.q_coeffs[1] * np.sqrt(fit.k_eff),
        fit.ar_jk.q_coeffs[2] * np.sqrt(fit.k_eff),
        fit.ar_jk.q_coeffs[0], fit.ar_jk.q_coeffs[1], fit.ar_jk.q_coeffs[2],
        fit.ar_jk.phi_coeffs[0], fit.ar_jk.phi_coeffs[1], fit.ar_jk.phi_coeffs[2],
        fit.ar_jk.phi_coeffs[3], fit.ar_jk.phi_coeffs[4],
        fit.max_leverage, fit.hlim.se, fit.hful.se,
    ]


def _max_rel_err(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) / max(abs(y), 1.0) for x, y in zip(a, b))


def _checksum_floats(vals: list[float]) -> str:
    # Deterministic rounded decimal checksum (10 significant digits) so bit-level FMA rounding agrees across engines
    payload = ",".join(f"{v:.10e}" for v in vals).encode("ascii")
    return hashlib.sha256(payload).hexdigest()[:16]


def bench_core_workload(
    label: str, n: int, k: int, seed: int, runs: int, neon_bin: Path
) -> dict[str, object]:
    y, x, z = _generate_manyiv_dataset(n, k, seed)

    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        out_neon = os.path.join(td, "out_neon.bin")
        out_c = os.path.join(td, "out_c.bin")
        out_rust = os.path.join(td, "out_rust.bin")
        write_core_binary_input(in_p, y, x, z, fuller_c=1.0)

        # Warmup 1 run per backend
        subprocess.run([str(neon_bin), in_p, out_neon], check=True)
        subprocess.run([str(C_BIN), in_p, out_c], check=True)
        subprocess.run([str(RUST_BIN), "bench-bin", in_p, out_rust], check=True)
        fit_manyiv(y, x, z, include_lasso_ridge=False, backend="numpy")

        neon_kernel_ms: list[float] = []
        neon_e2e_ms: list[float] = []
        c_kernel_ms: list[float] = []
        rust_kernel_ms: list[float] = []
        numpy_ms: list[float] = []

        for _ in range(runs):
            t0 = time.perf_counter_ns()
            subprocess.run([str(neon_bin), in_p, out_neon], check=True)
            t1 = time.perf_counter_ns()
            r_neon = parse_core_binary_output(out_neon)
            neon_kernel_ms.append(r_neon.elapsed_ns / 1e6)
            neon_e2e_ms.append((t1 - t0) / 1e6)

            subprocess.run([str(C_BIN), in_p, out_c], check=True)
            r_c = parse_core_binary_output(out_c)
            c_kernel_ms.append(r_c.elapsed_ns / 1e6)

            subprocess.run([str(RUST_BIN), "bench-bin", in_p, out_rust], check=True)
            r_rust = parse_core_binary_output(out_rust)
            rust_kernel_ms.append(r_rust.elapsed_ns / 1e6)

            tp0 = time.perf_counter_ns()
            fit_np = fit_manyiv(y, x, z, include_lasso_ridge=False, backend="numpy")
            tp1 = time.perf_counter_ns()
            numpy_ms.append((tp1 - tp0) / 1e6)

    v_neon = _result_vector(r_neon)
    v_c = _result_vector(r_c)
    v_rust = _result_vector(r_rust)
    v_np = _numpy_result_vector(fit_np)

    err_neon_c = _max_rel_err(v_neon, v_c)
    err_neon_rust = _max_rel_err(v_neon, v_rust)
    err_neon_np = _max_rel_err(v_neon, v_np)
    assert err_neon_c < 1e-11, f"NEON vs C parity failed: {err_neon_c}"
    assert err_neon_rust < 1e-11, f"NEON vs Rust parity failed: {err_neon_rust}"
    assert err_neon_np < 1e-11, f"NEON vs NumPy parity failed: {err_neon_np}"

    med_neon = statistics.median(neon_kernel_ms)
    med_neon_e2e = statistics.median(neon_e2e_ms)
    med_c = statistics.median(c_kernel_ms)
    med_rust = statistics.median(rust_kernel_ms)
    med_np = statistics.median(numpy_ms)

    dense_nxn_gb = (n * n * 8) / (1024 ** 3)
    our_mem_mb = (n * (k + 12) * 8) / (1024 ** 2)

    return {
        "label": label,
        "n": n,
        "k": k,
        "runs": runs,
        "dense_nxn_matrix_gb_avoided": round(dense_nxn_gb, 3),
        "working_memory_mb": round(our_mem_mb, 3),
        "median_ms": {
            "arm64_neon_macho_kernel": round(med_neon, 4),
            "arm64_neon_macho_e2e": round(med_neon_e2e, 4),
            "clang_o3_c_kernel": round(med_c, 4),
            "rust_release_kernel": round(med_rust, 4),
            "numpy_scipy": round(med_np, 4),
        },
        "speedup_neon_vs": {
            "clang_o3_c": round(med_c / med_neon, 3),
            "rust_release": round(med_rust / med_neon, 3),
            "numpy_scipy": round(med_np / med_neon, 3),
        },
        "parity_max_rel_err": {
            "neon_vs_c": float(f"{err_neon_c:.3e}"),
            "neon_vs_rust": float(f"{err_neon_rust:.3e}"),
            "neon_vs_numpy": float(f"{err_neon_np:.3e}"),
        },
        "checksums_sha256_16": {
            "neon": _checksum_floats(v_neon),
            "c": _checksum_floats(v_c),
            "rust": _checksum_floats(v_rust),
            "numpy": _checksum_floats(v_np),
        },
        "sample_estimates": {
            "ols": round(r_neon.ols, 6),
            "tsls": round(r_neon.tsls, 6),
            "jive1": round(r_neon.jive1, 6),
            "jive2": round(r_neon.jive2, 6),
            "hlim": round(r_neon.hlim, 6),
            "hful": round(r_neon.hful, 6),
            "se_hful": round(r_neon.se_hful, 6),
            "f_jk": round(r_neon.f_jk, 4),
        },
    }


def bench_hdfe_full_suite(runs: int) -> dict[str, object]:
    """Benchmark sparse 2-way HDFE absorption + full suite (Rust vs NumPy/SciPy)."""
    n, k = 30000, 20
    n_g1, n_g2 = 600, 150
    rng = np.random.default_rng(202699)
    g1 = rng.integers(0, n_g1, size=n, dtype=np.int64)
    g2 = rng.integers(0, n_g2, size=n, dtype=np.int64)
    fe1_eff = rng.standard_normal(n_g1) * 2.0
    fe2_eff = rng.standard_normal(n_g2) * 1.5
    fe_tot = fe1_eff[g1] + fe2_eff[g2]
    z = rng.standard_normal((n, k))
    u = rng.standard_normal(n)
    v = 0.7 * u + 0.7 * rng.standard_normal(n)
    eps = 0.8 * u + 0.6 * rng.standard_normal(n)
    pi = np.zeros(k)
    pi[:4] = [0.25, -0.20, 0.18, 0.15]
    x = z @ pi + 0.5 * fe_tot + v
    y = 1.5 * x + fe_tot + eps

    # Warmup
    fit_rust = fit_manyiv(y, x, z, fe_groups=[g1, g2], backend="rust")
    fit_np = fit_manyiv(y, x, z, fe_groups=[g1, g2], backend="numpy")

    rust_ms: list[float] = []
    np_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        fit_rust = fit_manyiv(y, x, z, fe_groups=[g1, g2], backend="rust")
        rust_ms.append((time.perf_counter_ns() - t0) / 1e6)

        t0 = time.perf_counter_ns()
        fit_np = fit_manyiv(y, x, z, fe_groups=[g1, g2], backend="numpy")
        np_ms.append((time.perf_counter_ns() - t0) / 1e6)

    diff_hful = abs(fit_rust.hful.beta - fit_np.hful.beta)
    diff_fjk = abs(fit_rust.f_jk.f_jk - fit_np.f_jk.f_jk)
    diff_lasso = abs(fit_rust.lasso_iv.beta_post_lasso - fit_np.lasso_iv.beta_post_lasso)
    assert diff_hful < 1e-9, f"HDFE HFUL diff: {diff_hful}"
    assert diff_fjk < 1e-8, f"HDFE F_JK diff: {diff_fjk}"
    assert diff_lasso < 1e-8, f"HDFE Lasso diff: {diff_lasso}"

    med_rust = statistics.median(rust_ms)
    med_np = statistics.median(np_ms)
    return {
        "label": "2-way sparse HDFE (600 x 150 FE) + full suite (JIVE/HLIM/HFUL/F_JK/AR_JK/Lasso/Ridge)",
        "n": n,
        "k": k,
        "fe_levels": [n_g1, n_g2],
        "absorbed_dof": fit_rust.absorbed_dof,
        "runs": runs,
        "median_ms": {
            "rust_release_e2e": round(med_rust, 4),
            "numpy_scipy": round(med_np, 4),
        },
        "speedup_rust_vs_numpy": round(med_np / med_rust, 3),
        "parity_abs_err": {
            "hful_beta": float(f"{diff_hful:.3e}"),
            "f_jk": float(f"{diff_fjk:.3e}"),
            "post_lasso_beta": float(f"{diff_lasso:.3e}"),
        },
        "estimates": {
            "hful_beta": round(fit_rust.hful.beta, 6),
            "ijive_beta": round(fit_rust.ijive.beta, 6),
            "f_jk": round(fit_rust.f_jk.f_jk, 4),
            "post_lasso_beta": round(fit_rust.lasso_iv.beta_post_lasso, 6),
            "lasso_selected_count": len(fit_rust.lasso_iv.selected_indices),
            "ridge_jk_beta": round(fit_rust.ridge_iv.beta_ridge_jk, 6),
        },
    }


def main() -> None:
    neon_bin = ensure_neon_binary(rebuild=True)
    macho_info = inspect_macho_binary(neon_bin)

    runs = 9
    workloads = [
        bench_core_workload("medium_micro_N5k_K24", 5_000, 24, 202601, runs, neon_bin),
        bench_core_workload("judge_leniency_N25k_K32", 25_000, 32, 202602, runs, neon_bin),
        bench_core_workload("large_shiftshare_N100k_K40", 100_000, 40, 202603, runs, neon_bin),
    ]
    hdfe_bench = bench_hdfe_full_suite(runs=7)

    results = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "host": {
            "cpu": _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "clang": _cmd_out(["clang", "--version"]).splitlines()[0],
            "rustc": _cmd_out(["rustc", "--version"]),
            "cargo": _cmd_out(["cargo", "--version"]),
        },
        "macho_binary": macho_info,
        "core_benchmarks": workloads,
        "hdfe_full_suite_benchmark": hdfe_bench,
    }

    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {RESULTS_PATH}")
    for w in workloads:
        m = w["median_ms"]
        s = w["speedup_neon_vs"]
        print(
            f"  {w['label']:28s} | NEON={m['arm64_neon_macho_kernel']:7.3f}ms "
            f"| C -O3={m['clang_o3_c_kernel']:7.3f}ms ({s['clang_o3_c']:.2f}x) "
            f"| Rust={m['rust_release_kernel']:7.3f}ms ({s['rust_release']:.2f}x) "
            f"| NumPy={m['numpy_scipy']:7.3f}ms ({s['numpy_scipy']:.2f}x) "
            f"| avoids {w['dense_nxn_matrix_gb_avoided']:.2f} GB N×N"
        )
    print(
        f"  {'hdfe_2way_full_suite':28s} | Rust={hdfe_bench['median_ms']['rust_release_e2e']:7.3f}ms "
        f"| NumPy={hdfe_bench['median_ms']['numpy_scipy']:7.3f}ms "
        f"({hdfe_bench['speedup_rust_vs_numpy']:.2f}x)"
    )


if __name__ == "__main__":
    main()

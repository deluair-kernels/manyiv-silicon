"""Tests for standalone Apple Silicon ARM64 + NEON Mach-O executable emission and parity."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from manyiv_silicon.engine import fit_manyiv
from manyiv_silicon.neon_kernel import (
    ensure_neon_binary,
    inspect_macho_binary,
    parse_core_binary_output,
    run_neon_kernel,
    write_core_binary_input,
)

ROOT = Path(__file__).resolve().parent.parent
C_BIN = ROOT / "benchmarks" / "reference_c"
RUST_BIN = ROOT / "target" / "release" / "manyiv-cli"


def test_macho_emission_signature_and_real_neon_instructions() -> None:
    bin_path = ensure_neon_binary(rebuild=True)
    info = inspect_macho_binary(bin_path)

    assert info["codesign_valid"] is True
    assert info["has_hardware_timer"] is True
    # Only Apple OS kernel ABI libSystem (zero third-party runtime dependencies)
    dylibs = info["dylibs"]
    assert isinstance(dylibs, list)
    for d in dylibs:
        assert d.startswith("/usr/lib/libSystem"), f"Unexpected dylib dependency: {d}"

    counts = info["neon_instruction_counts"]
    assert isinstance(counts, dict)
    for mnem in ("fmla.2d", "fadd.2d", "fsub.2d", "fmul.2d", "fdiv.2d", "faddp.2d", "ld1.2d", "st1.2d", "dup.2d", "fcmgt.2d"):
        assert counts[mnem] > 0, f"Missing expected NEON instruction {mnem}"


@pytest.mark.parametrize("n,k,fuller_c", [(257, 9, 1.0), (1003, 17, 4.0), (2048, 24, 1.0)])
def test_four_way_parity_neon_c_rust_numpy(n: int, k: int, fuller_c: float) -> None:
    rng = np.random.default_rng(1000 + n + k)
    z = rng.standard_normal((n, k))
    u = rng.standard_normal(n)
    het = np.sqrt(0.4 + np.abs(z[:, 0]))
    v = het * (0.7 * u + 0.7 * rng.standard_normal(n))
    eps = het * (0.8 * u + 0.6 * rng.standard_normal(n))
    pi = np.linspace(0.08, 0.25, k) / np.sqrt(k / 8.0)
    x = z @ pi + v
    y = 1.65 * x + eps

    neon_bin = ensure_neon_binary()
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        out_neon = os.path.join(td, "out_neon.bin")
        out_c = os.path.join(td, "out_c.bin")
        out_rust = os.path.join(td, "out_rust.bin")
        write_core_binary_input(in_p, y, x, z, fuller_c=fuller_c)

        subprocess.run([str(neon_bin), in_p, out_neon], check=True)
        subprocess.run([str(C_BIN), in_p, out_c], check=True)
        subprocess.run([str(RUST_BIN), "bench-bin", in_p, out_rust], check=True)

        r_neon = parse_core_binary_output(out_neon)
        r_c = parse_core_binary_output(out_c)
        r_rust = parse_core_binary_output(out_rust)

    fit_np = fit_manyiv(y, x, z, fuller_c=fuller_c, include_lasso_ridge=False, backend="numpy")
    fit_neon_api = fit_manyiv(y, x, z, fuller_c=fuller_c, include_lasso_ridge=False, backend="neon")

    assert r_neon.elapsed_ns > 0
    for field in ("ols", "tsls", "jive1", "jive2", "hlim", "hful", "alpha_hlim", "alpha_hful", "f_jk", "upsilon_hat", "q_yy", "q_xy", "q_xx", "max_leverage", "se_hlim", "se_hful"):
        vn = getattr(r_neon, field)
        vc = getattr(r_c, field)
        vr = getattr(r_rust, field)
        assert abs(vn - vc) / max(abs(vc), 1.0) < 1e-11, f"NEON vs C mismatch on {field}: {vn} vs {vc}"
        assert abs(vn - vr) / max(abs(vr), 1.0) < 1e-11, f"NEON vs Rust mismatch on {field}: {vn} vs {vr}"

    for i in range(3):
        assert abs(r_neon.q_coeffs[i] - fit_np.ar_jk.q_coeffs[i]) / max(abs(fit_np.ar_jk.q_coeffs[i]), 1.0) < 1e-11
    for i in range(5):
        assert abs(r_neon.phi_coeffs[i] - fit_np.ar_jk.phi_coeffs[i]) / max(abs(fit_np.ar_jk.phi_coeffs[i]), 1.0) < 1e-11

    assert abs(fit_neon_api.hful.beta - fit_np.hful.beta) < 1e-12
    assert abs(fit_neon_api.hful.se - fit_np.hful.se) < 1e-12
    assert abs(fit_neon_api.f_jk.f_jk - fit_np.f_jk.f_jk) < 1e-11


def test_run_neon_kernel_convenience_wrapper() -> None:
    rng = np.random.default_rng(77)
    z = rng.standard_normal((512, 12))
    x = z @ np.full(12, 0.2) + rng.standard_normal(512)
    y = 2.0 * x + rng.standard_normal(512)
    r = run_neon_kernel(y, x, z)
    assert np.isfinite(r.hful)
    assert abs(r.hful - 2.0) < 0.35
    assert r.f_jk > 4.14

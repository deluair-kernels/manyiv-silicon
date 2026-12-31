"""Python wrapper for the standalone Apple Silicon ARM64 + NEON Mach-O kernel."""

from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manyiv_silicon.macho_emitter import MAGIC_CORE, OUT_BYTES, emit_macho_executable

DEFAULT_BINARY_PATH = Path(__file__).resolve().parent.parent / "build" / "manyiv_neon_kernel"


@dataclass(frozen=True)
class NeonKernelResult:
    """Outputs computed by the standalone ARM64+NEON Mach-O executable."""

    elapsed_ns: int
    ols: float
    tsls: float
    jive1: float
    jive2: float
    hlim: float
    hful: float
    alpha_hlim: float
    alpha_hful: float
    f_jk: float
    upsilon_hat: float
    q_yy: float
    q_xy: float
    q_xx: float
    q_coeffs: tuple[float, float, float]
    phi_coeffs: tuple[float, float, float, float, float]
    max_leverage: float
    se_hlim: float
    se_hful: float


def ensure_neon_binary(path: str | Path | None = None, rebuild: bool = False) -> Path:
    """Emit (if missing or rebuild=True) and ad-hoc codesign the ARM64+NEON Mach-O executable."""
    target = Path(path) if path is not None else DEFAULT_BINARY_PATH
    if rebuild or not target.exists():
        emit_macho_executable(target, sign=True)
    return target


def write_core_binary_input(
    path: str | Path,
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    fuller_c: float = 1.0,
) -> int:
    """Serialize (y, x, Z) into 64-byte aligned column-major binary format for NEON/C/Rust kernels."""
    y_arr = np.ascontiguousarray(y, dtype="<f8").ravel()
    x_arr = np.ascontiguousarray(x, dtype="<f8").ravel()
    z_arr = np.asarray(z, dtype="<f8")
    if z_arr.ndim != 2:
        raise ValueError("Z must be 2-dimensional (N, K)")
    n, k = z_arr.shape
    if y_arr.shape[0] != n or x_arr.shape[0] != n:
        raise ValueError(f"Dimension mismatch: y={y_arr.shape}, x={x_arr.shape}, Z={z_arr.shape}")

    if n < 3 or not 0 < k < n or not np.isfinite(fuller_c) or fuller_c < 0:
        raise ValueError("Require N >= 3, 0 < K < N and finite nonnegative Fuller adjustment")
    if not all(np.isfinite(v).all() for v in (x_arr,y_arr,z_arr)):
        raise ValueError("Non-finite core data")
    n_pad = ((n + 7) // 8) * 8
    hdr = struct.pack("<QQQQdQQQ", MAGIC_CORE, n, k, n_pad, float(fuller_c), 0, 0, 0)
    yp = np.zeros(n_pad, dtype="<f8")
    xp = np.zeros(n_pad, dtype="<f8")
    zp = np.zeros((k, n_pad), dtype="<f8")
    yp[:n] = y_arr
    xp[:n] = x_arr
    zp[:, :n] = z_arr.T

    with open(path, "wb") as f:
        f.write(hdr)
        f.write(yp.tobytes())
        f.write(xp.tobytes())
        f.write(zp.tobytes())
    return n_pad


def parse_core_binary_output(path: str | Path) -> NeonKernelResult:
    """Parse 200-byte binary output emitted by NEON Mach-O, C -O3, or Rust bench-bin kernels."""
    raw = Path(path).read_bytes()
    if len(raw) != OUT_BYTES:
        raise ValueError(f"Expected {OUT_BYTES} bytes, got {len(raw)}")
    unpacked = struct.unpack("<Q24d", raw)
    elapsed_ns = unpacked[0]
    v = unpacked[1:]
    return NeonKernelResult(
        elapsed_ns=elapsed_ns,
        ols=v[0],
        tsls=v[1],
        jive1=v[2],
        jive2=v[3],
        hlim=v[4],
        hful=v[5],
        alpha_hlim=v[6],
        alpha_hful=v[7],
        f_jk=v[8],
        upsilon_hat=v[9],
        q_yy=v[10],
        q_xy=v[11],
        q_xx=v[12],
        q_coeffs=(v[13], v[14], v[15]),
        phi_coeffs=(v[16], v[17], v[18], v[19], v[20]),
        max_leverage=v[21],
        se_hlim=v[22],
        se_hful=v[23],
    )


def run_neon_kernel(
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    fuller_c: float = 1.0,
    binary_path: str | Path | None = None,
) -> NeonKernelResult:
    """Execute the standalone Apple Silicon ARM64+NEON Mach-O kernel on (y, x, Z)."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim!=2 or not z.size or not np.isfinite(z).all() or np.linalg.cond(z)>1e5:
        raise ValueError("Raw NEON requires a well-conditioned full-rank instrument matrix")
    bin_path = ensure_neon_binary(binary_path)
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        out_p = os.path.join(td, "out.bin")
        write_core_binary_input(in_p, y, x, z, fuller_c=fuller_c)
        proc = subprocess.run([str(bin_path), in_p, out_p], capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ARM64+NEON kernel failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')}"
            )
        return parse_core_binary_output(out_p)


def inspect_macho_binary(binary_path: str | Path | None = None) -> dict[str, object]:
    """Verify ad-hoc signature, zero third-party dylibs, and real NEON SIMD instruction counts."""
    bin_path = ensure_neon_binary(binary_path)
    dis = subprocess.check_output(["otool", "-tV", str(bin_path)], text=True)
    dylibs_raw = subprocess.check_output(["otool", "-L", str(bin_path)], text=True)
    cs = subprocess.run(["codesign", "-v", str(bin_path)], capture_output=True, text=True)

    neon_mnemonics = [
        "fmla.2d", "fadd.2d", "fsub.2d", "fmul.2d", "fdiv.2d",
        "faddp.2d", "ld1.2d", "st1.2d", "dup.2d", "fcmgt.2d",
    ]
    counts = {m: dis.count(m) for m in neon_mnemonics}
    dylibs = [line.strip().split(" ")[0] for line in dylibs_raw.splitlines()[1:] if line.strip()]
    return {
        "binary_path": str(bin_path),
        "size_bytes": os.path.getsize(bin_path),
        "codesign_valid": cs.returncode == 0,
        "dylibs": dylibs,
        "neon_instruction_counts": counts,
        "has_hardware_timer": "CNTVCT_EL0" in dis,
    }

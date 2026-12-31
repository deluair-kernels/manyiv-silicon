"""manyiv-silicon: Apple Silicon ARM64+NEON & Rust Many-Weak-IV Econometrics."""

from __future__ import annotations

from manyiv_silicon.engine import (
    ArSetSummary,
    EstimatorSummary,
    FjkSummary,
    JackknifeArSummary,
    LassoIvSummary,
    ManyIvFit,
    RidgeIvSummary,
    absorb_hdfe_numpy,
    bcch_lasso_iv_numpy,
    fit_manyiv,
    invert_quartic_ar_set,
    ridge_jackknife_iv_numpy,
)
from manyiv_silicon.empirical import fit_file, iv_inference
from manyiv_silicon.macho_emitter import emit_macho_executable
from manyiv_silicon.neon_kernel import (
    NeonKernelResult,
    ensure_neon_binary,
    inspect_macho_binary,
    run_neon_kernel,
)

__all__ = [
    "ArSetSummary",
    "EstimatorSummary",
    "FjkSummary",
    "JackknifeArSummary",
    "LassoIvSummary",
    "ManyIvFit",
    "NeonKernelResult",
    "RidgeIvSummary",
    "absorb_hdfe_numpy",
    "bcch_lasso_iv_numpy",
    "emit_macho_executable",
    "ensure_neon_binary",
    "fit_manyiv",
    "fit_file",
    "iv_inference",
    "inspect_macho_binary",
    "invert_quartic_ar_set",
    "ridge_jackknife_iv_numpy",
    "run_neon_kernel",
]

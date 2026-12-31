"""Command-line interface for `manyiv-silicon`."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from manyiv_silicon.empirical import METHODS, fit_file
from manyiv_silicon.engine import fit_manyiv
from manyiv_silicon.neon_kernel import ensure_neon_binary, inspect_macho_binary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="manyiv-silicon",
        description="Apple Silicon ARM64+NEON & Rust Many-Weak-IV Econometrics CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_emit = sub.add_parser("emit", help="Emit and codesign standalone ARM64+NEON Mach-O binary")
    p_emit.add_argument("--out", default=None, help="Output binary path (default: build/manyiv_neon_kernel)")

    p_ins = sub.add_parser("inspect", help="Inspect emitted Mach-O binary signature & NEON instructions")
    p_ins.add_argument("--bin", dest="bin_path", default=None)

    p_demo = sub.add_parser(
        "demo", help="Run synthetic heteroskedastic many-IV demonstration"
    )
    p_demo.add_argument("-n", type=int, default=5000)
    p_demo.add_argument("-k", type=int, default=40)
    p_demo.add_argument("--backend", choices=["numpy", "neon", "rust"], default="neon")
    p_demo.add_argument("--seed", type=int, default=2026)

    fit = sub.add_parser("fit", help="Estimate from CSV or JSON records")
    fit.add_argument("path")
    fit.add_argument("--y", required=True)
    fit.add_argument("--x", required=True)
    fit.add_argument("--z", nargs="+", required=True)
    fit.add_argument("--controls", nargs="+", default=[])
    fit.add_argument("--no-intercept", action="store_false", dest="intercept")
    fit.add_argument("--cluster")
    fit.add_argument("--method", choices=METHODS, default="HC1")
    fit.add_argument("--lags", type=int, default=0)
    fit.add_argument("--draws", type=int, default=999)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--backend", choices=["numpy", "neon", "rust"], default="numpy")
    fit.add_argument(
        "--variance-mode", choices=["factorized", "exact"], default="factorized"
    )

    args = parser.parse_args(argv)
    if args.cmd == "fit":
        options = vars(args).copy()
        del options["cmd"]
        try:
            print(json.dumps(fit_file(**options), indent=2, allow_nan=False))
        except (ValueError, OSError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
            parser.error(str(exc))
        return 0
    if args.cmd == "emit":
        path = ensure_neon_binary(args.out, rebuild=True)
        print(f"Emitted signed ARM64+NEON Mach-O executable: {path}")
        return 0
    if args.cmd == "inspect":
        info = inspect_macho_binary(args.bin_path)
        print(json.dumps(info, indent=2))
        return 0 if info["codesign_valid"] else 1
    if args.cmd == "demo":
        rng = np.random.default_rng(args.seed)
        z = rng.standard_normal((args.n, args.k))
        u = rng.standard_normal(args.n)
        het = np.sqrt(0.5 + np.abs(z[:, 0]))
        v = het * (0.75 * u + 0.66 * rng.standard_normal(args.n))
        eps = het * (0.80 * u + 0.60 * rng.standard_normal(args.n))
        pi = np.full(args.k, 0.35 / np.sqrt(args.k))
        x = z @ pi + v
        y = 1.5 * x + eps
        res = fit_manyiv(y, x, z, backend=args.backend)
        print(f"manyiv-silicon demo (N={res.n}, K={res.k_eff}, backend={res.backend}, true beta=1.500)")
        for est in (res.ols, res.tsls, res.jive1, res.jive2, res.ijive, res.ujive, res.hlim, res.hful):
            print(f"  {est.name:6s}: beta={est.beta: .5f}  SE={est.se:.5f}")
        print(f"  F_JK  : {res.f_jk.f_jk: .3f} (cutoff 4.14 -> strong={res.f_jk.strong_for_jive_wald})")
        print(f"  AR_JK 95% CS (1-sided, {res.ar_jk.cs_one_sided.topology}): {res.ar_jk.cs_one_sided.intervals}")
        if res.lasso_iv is not None:
            print(f"  Post-Lasso-IV: beta={res.lasso_iv.beta_post_lasso: .5f} (|S|={len(res.lasso_iv.selected_indices)})")
        if res.ridge_iv is not None:
            print(f"  Ridge-JK-IV  : beta={res.ridge_iv.beta_ridge_jk: .5f} (lam*={res.ridge_iv.lambda_opt:.3g})")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

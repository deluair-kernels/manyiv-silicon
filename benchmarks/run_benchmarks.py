"""Local same-host comparisons on fixed public inputs."""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path


import numpy as np
import scipy


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manyiv_silicon.engine import fit_manyiv  # noqa: E402
from manyiv_silicon.neon_kernel import (  # noqa: E402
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


def _result_vector(r) -> list[float]:
    return [
        r.ols,
        r.tsls,
        r.jive1,
        r.jive2,
        r.hlim,
        r.hful,
        r.alpha_hlim,
        r.alpha_hful,
        r.f_jk,
        r.upsilon_hat,
        r.q_yy,
        r.q_xy,
        r.q_xx,
        r.q_coeffs[0],
        r.q_coeffs[1],
        r.q_coeffs[2],
        r.phi_coeffs[0],
        r.phi_coeffs[1],
        r.phi_coeffs[2],
        r.phi_coeffs[3],
        r.phi_coeffs[4],
        r.max_leverage,
        r.se_hlim,
        r.se_hful,
    ]


def _numpy_result_vector(fit) -> list[float]:
    return [
        fit.ols.beta,
        fit.tsls.beta,
        fit.jive1.beta,
        fit.jive2.beta,
        fit.hlim.beta,
        fit.hful.beta,
        fit.hlim.aux_alpha,
        fit.hful.aux_alpha,
        fit.f_jk.f_jk,
        fit.f_jk.upsilon_hat,
        fit.ar_jk.q_coeffs[0] * np.sqrt(fit.k_eff),
        -0.5 * fit.ar_jk.q_coeffs[1] * np.sqrt(fit.k_eff),
        fit.ar_jk.q_coeffs[2] * np.sqrt(fit.k_eff),
        fit.ar_jk.q_coeffs[0],
        fit.ar_jk.q_coeffs[1],
        fit.ar_jk.q_coeffs[2],
        fit.ar_jk.phi_coeffs[0],
        fit.ar_jk.phi_coeffs[1],
        fit.ar_jk.phi_coeffs[2],
        fit.ar_jk.phi_coeffs[3],
        fit.ar_jk.phi_coeffs[4],
        fit.max_leverage,
        fit.hlim.se,
        fit.hful.se,
    ]


NAMES = (
    "ols tsls jive1 jive2 hlim hful alpha_hlim alpha_hful f_jk upsilon "
    "q_yy q_xy q_xx q0 q1 q2 phi0 phi1 phi2 phi3 phi4 max_leverage se_hlim se_hful"
).split()
STATA = "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
R = "/opt/homebrew/bin/Rscript"
DATA = ROOT / "data"
SIPP = DATA / "sipp1991_401k.csv"
PANEL = DATA / "ff49_daily_2000_2026.csv.gz"
RUNS = 7


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def designs():
    import pandas as pd

    df = pd.read_csv(SIPP)
    controls = np.column_stack(
        [
            np.ones(len(df)),
            df[
                ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
            ],
        ]
    )
    q = np.linalg.qr(controls, mode="reduced")[0]
    z = (
        pd.get_dummies(df.age // 2, dtype=float).to_numpy()
        * df.e401.to_numpy()[:, None]
    )
    raw = np.column_stack([df.net_tfa / 100000, df.p401, z])
    partial = raw - q @ (q.T @ raw)
    yield "SIPP", partial, raw, controls

    returns = pd.read_csv(PANEL).to_numpy()[:, 1:]
    # Each window stays within its industry. Columns are current, lag 1, lags 2..25.
    windows = np.lib.stride_tricks.sliding_window_view(returns, 26, axis=0)
    yield "French", windows[:, :, ::-1].reshape(-1, 26), None, None


def python_worker(n, k):
    matrix = np.fromfile("input.bin", dtype="<f8", offset=64).reshape(k + 2, -1)[:, :n]
    y, x, z = matrix[0], matrix[1], matrix[2:].T
    start = time.perf_counter_ns()
    fit = fit_manyiv(y, x, z, include_lasso_ridge=False)
    ms = (time.perf_counter_ns() - start) / 1e6
    np.savetxt("python.txt", [ms, *_numpy_result_vector(fit)])


def compare(matrix, neon):
    import pandas as pd

    n, k = len(matrix), matrix.shape[1] - 2
    with tempfile.TemporaryDirectory() as temp:
        wd = Path(temp)
        path = wd / "input.bin"
        write_core_binary_input(path, matrix[:, 0], matrix[:, 1], matrix[:, 2:])
        pd.DataFrame(matrix, columns=["y", "x"] + [f"z{i}" for i in range(k)]).to_stata(
            wd / "input.dta", write_index=False
        )
        cmds = {
            "NEON": [neon, "input.bin", "out.bin"],
            "Clang": [C_BIN, "input.bin", "out.bin"],
            "Rust": [RUST_BIN, "bench-bin", "input.bin", "out.bin"],
            "Python": [
                sys.executable,
                Path(__file__).resolve(),
                "worker",
                str(n),
                str(k),
            ],
            "R": [R, "--vanilla", ROOT / "benchmarks/bench.R", str(n), str(k)],
            "Mata": [STATA, "-b", "do", ROOT / "benchmarks/bench_mata.do"],
            "Stata": [STATA, "-b", "do", ROOT / "benchmarks/bench_stata.do"],
        }
        records = {key: [] for key in cmds}
        values = {}
        for rep in range(RUNS + 1):
            order = list(cmds)
            shift = rep % len(order)
            for key in order[shift:] + order[:shift]:
                cmd = cmds[key]
                out = wd / {
                    "Mata": "mata.txt",
                    "Python": "python.txt",
                    "Stata": "stata.txt",
                    "R": "r.txt",
                }.get(key, "out.bin")
                out.unlink(missing_ok=True)
                start = time.perf_counter_ns()
                subprocess.run(cmd, cwd=wd, check=True, stdout=subprocess.DEVNULL)
                wall = (time.perf_counter_ns() - start) / 1e6
                if key in ("Stata", "Mata"):
                    log = (wd / ("bench_" + key.lower() + ".log")).read_text()
                    if not out.exists():
                        raise RuntimeError(log[-700:])
                    stata_version = [
                        line.split("/")[-1].strip()
                        for line in log.splitlines()
                        if "StataNow 19." in line or "Standard Edition" in line
                    ][:2]
                if out.suffix == ".bin":
                    result = parse_core_binary_output(out)
                    ms, vec = result.elapsed_ns / 1e6, _result_vector(result)
                else:
                    ms, *vec = np.loadtxt(out).tolist()
                fields = ["tsls"] if key == "Stata" else NAMES
                if not np.all(np.isfinite([ms, *vec])) or not 0 < ms <= wall + 1:
                    raise ValueError((key, ms, wall, vec))
                row = dict(zip(fields, vec, strict=True))
                if key in values and row != values[key]:
                    raise ValueError(f"Non-reproducible output from {key}")
                values[key] = row
                if rep:
                    records[key].append([ms, wall])
            print(n, rep, flush=True)

        summary = {}
        for key, rows in records.items():
            diff = {f: abs(v - values["Python"][f]) for f, v in values[key].items()}
            scaled = {f: d / max(1, abs(values["Python"][f])) for f, d in diff.items()}
            print(
                key,
                np.median(rows, axis=0),
                max(diff.items(), key=lambda pair: pair[1]),
                max(scaled.values()),
                flush=True,
            )
            if max(diff.values()) > 1e-10:
                raise ValueError((key, diff))
            summary[key] = dict(
                compute_ms=statistics.median(r[0] for r in rows),
                wall_ms=statistics.median(r[1] for r in rows),
                samples_ms=rows,
                values=values[key],
                absolute_errors=diff,
                max_abs=max(diff.values()),
                max_scaled=max(scaled.values()),
            )
        return dict(
            n=n,
            k=k,
            input_sha256=digest(path),
            stata_banner=stata_version,
            engines=summary,
        )


def empirical(raw, controls):
    from manyiv_silicon import iv_inference

    y, x = raw[:, 0], raw[:, 1]
    results = {}
    for label, z in [
        ("eligibility", raw[:, 2:].sum(axis=1)),
        ("age_interactions", raw[:, 2:]),
    ]:
        f = fit_manyiv(y, x, z, controls, variance_mode="exact")
        # Compare the same factorized AR inversion across backends and units.
        scaled = fit_manyiv(y, x, z, controls, include_lasso_ridge=False)
        dollars_fit = fit_manyiv(
            y * 1e5, x, z, controls, backend="rust", include_lasso_ridge=False
        )
        for side in ("cs_one_sided", "cs_two_sided"):
            ref = getattr(scaled.ar_jk, side)
            actual = getattr(dollars_fit.ar_jk, side)
            if ref.topology != actual.topology or len(ref.intervals) != len(
                actual.intervals
            ):
                raise ValueError("AR set topology changed in dollar units")
            np.testing.assert_allclose(
                np.asarray(actual.intervals) / 1e5, ref.intervals, rtol=0, atol=1e-10
            )
        # Independent unpartialled 2SLS via full first and second stage least squares.
        design = np.column_stack((controls, z))
        fitted = design @ np.linalg.lstsq(design, x, rcond=None)[0]
        beta = np.linalg.lstsq(np.column_stack((controls, fitted)), y, rcond=None)[0][
            -1
        ]
        if abs(f.tsls.beta - beta) > 1e-10:
            raise ValueError("Full and partialled 2SLS disagree")
        q = np.polynomial.Polynomial(f.ar_jk.q_coeffs)
        v = np.polynomial.Polynomial(f.ar_jk.phi_coeffs)
        cs = f.ar_jk.cs_one_sided
        boundary = q * q - cs.critical_value**2 * v
        if cs.topology == "empty":
            if (
                any(np.isreal(boundary.roots()))
                or any(np.isreal(q.roots()))
                or q(0) <= 0
                or boundary(0) <= 0
            ):
                raise ValueError("Could not certify empty set")
        for lo, hi in cs.intervals:
            for b in (lo, hi):
                if abs(f.ar_jk.evaluate(b)[2] - cs.critical_value) > 1e-8:
                    raise ValueError("Bad AR endpoint")
        dollars = {
            key: 1e5 * getattr(f, key).beta
            for key in (
                "ols",
                "tsls",
                "jive1",
                "jive2",
                "ijive",
                "ujive",
                "hlim",
                "hful",
            )
        }
        dollars.update(
            post_lasso=1e5 * f.lasso_iv.beta_post_lasso,
            ridge_jk=1e5 * f.ridge_iv.beta_ridge_jk,
        )
        results[label] = dict(
            k=f.k_eff,
            estimates_usd=dollars,
            hc1_usd={k: 1e5 * s for k, s in iv_inference(y, x, z, controls).items()},
            f_jk_exact=f.f_jk.f_jk,
            ar95_one_sided_usd=(1e5 * np.asarray(cs.intervals)).tolist(),
            topology=cs.topology,
            full_tsls_abs_diff_usd=1e5 * abs(f.tsls.beta - beta),
        )
    return results


def main():
    import pandas as pd

    neon = ensure_neon_binary()
    info = inspect_macho_binary(neon)
    del info["binary_path"]
    report = dict(
        utc=datetime.now(UTC).isoformat(),
        host=platform.platform(),
        cpu=_cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
        memory_bytes=int(_cmd_out(["sysctl", "-n", "hw.memsize"])),
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        clang=_cmd_out(["clang", "--version"]).splitlines()[0],
        flags="-O3 -mcpu=native",
        rust=_cmd_out(["rustc", "--version"]),
        R=_cmd_out([R, "--version"]),
        neon=info,
        sha256={p.name: digest(p) for p in (SIPP, PANEL)},
        runs=RUNS,
        samples_order=["compute_ms", "wall_ms"],
        warmups=1,
        reference="Python",
        workloads={},
    )
    for name, matrix, raw, w in designs():
        if name == "SIPP":
            report["sipp_empirical"] = empirical(raw, w)
        workload = compare(matrix, neon)
        report["workloads"][name] = workload
        stats = workload["engines"]
        if stats["NEON"]["compute_ms"] > stats["Clang"]["compute_ms"]:
            raise ValueError("NEON slower than Clang")
        for record in stats.values():
            record["compute_vs_neon"] = (
                record["compute_ms"] / stats["NEON"]["compute_ms"]
            )
            record["wall_vs_neon"] = record["wall_ms"] / stats["NEON"]["wall_ms"]
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    RESULTS_PATH.write_text(output)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        python_worker(*map(int, sys.argv[2:]))
    else:
        main()

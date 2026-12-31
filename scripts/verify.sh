#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-/usr/local/bin/python3.13}"
if ! "$PYTHON" -c "import numpy, scipy, pytest" >/dev/null 2>&1; then
    PYTHON="python3"
fi

echo "=== [1/6] Zero Hosted GitHub Actions CI Check ==="
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) 2>/dev/null)" ]; then
    echo "FAIL: Hosted GitHub Actions workflow detected in .github/workflows/."
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" "$ROOT_DIR"
fi
if git ls-files | grep -E '(^|/)([.]status|[.]prompt[.]txt|[.]runner[.]sh|[.]run[.]log|[.]events[.]jsonl|[.]last[.]md|.*[.]DONE|.*[.]log|.*[.]dta|target/.*|__pycache__/.*)$'; then
    echo "FAIL: tracked runner or build artifacts"
    exit 1
fi
for name in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md run.DONE target/check __pycache__/check run.log input.dta; do
    git check-ignore -q --no-index "$name"
done
"$PYTHON" - <<'CHECK'
import hashlib, pathlib
manifest = pathlib.Path("data/MANIFEST.md").read_text()
for path in pathlib.Path("data").glob("*.csv*"):
    if path.stat().st_size > 3_000_000 or f"| {path.name} | `{hashlib.sha256(path.read_bytes()).hexdigest()}` |" not in manifest:
        raise SystemExit(f"Check size and digest of {path}")
CHECK
echo "PASS: No hosted CI, no tracked runner debris, manifest matches data."

echo "=== [2/6] Portable Rust Crate Release Build & Unit Tests ==="
cargo test --release
cargo build --release --bin manyiv-cli
echo "PASS: Rust release build & tests green."

echo "=== [3/6] Clang -O3 C Reference Build ==="
clang -O3 -mcpu=native -Wall -Wextra benchmarks/reference.c -lm -o benchmarks/reference_c
echo "PASS: Clang -O3 C reference compiled cleanly."

echo "=== [4/6] Emit, Codesign & Disassemble Apple Silicon ARM64+NEON Mach-O Binary ==="
"$PYTHON" -m manyiv_silicon.cli emit --out build/manyiv_neon_kernel
"$PYTHON" -m manyiv_silicon.cli inspect --bin build/manyiv_neon_kernel
echo "PASS: ARM64+NEON Mach-O binary emitted, signed, and verified."

echo "=== [5/6] Pytest Full Parity, HDFE, Monte Carlo & Edge-Case Suite ==="
"$PYTHON" -m pytest -v tests/
echo "PASS: All pytest suites passed."

echo "=== [6/6] Regenerate Real Same-Host 7+ Run Median Benchmarks (benchmarks/results.json) ==="
BENCH_PYTHON="${BENCH_PYTHON:-/tmp/sota-venv/bin/python}"
"$BENCH_PYTHON" benchmarks/run_benchmarks.py
echo "PASS: benchmarks/results.json regenerated and verified."

echo "=== ALL LOCAL CI GATES PASSED ==="

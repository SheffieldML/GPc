#!/usr/bin/env bash
# CIP-0054 Phase 2: fail if any hub file's lcov line rate is below its floor.
# Thresholds: scripts/hub_coverage_thresholds.txt (or HUB_COVERAGE_THRESHOLDS).
# Usage: ./scripts/check_hub_coverage.sh [coverage.info] [out_dir]
set -euo pipefail

INFO="${1:-coverage.info}"
OUT_DIR="${2:-hub_coverage}"
THRESHOLDS="${HUB_COVERAGE_THRESHOLDS:-scripts/hub_coverage_thresholds.txt}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ ! "$THRESHOLDS" = /* ]]; then
  THRESHOLDS="$ROOT/$THRESHOLDS"
fi

if [[ ! -f "$INFO" ]]; then
  echo "ERROR: missing lcov info file: $INFO" >&2
  exit 1
fi
if [[ ! -f "$THRESHOLDS" ]]; then
  echo "ERROR: missing thresholds file: $THRESHOLDS" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
LCOV_IGNORE="${LCOV_IGNORE:-unused,empty,mismatch}"

fail=0
while read -r file thr; do
  [[ -z "${file:-}" || "$file" =~ ^# ]] && continue
  [[ -z "${thr:-}" ]] && continue
  out="$OUT_DIR/${file%.cpp}.info"
  lcov --ignore-errors "$LCOV_IGNORE" \
    --extract "$INFO" "*/$file" \
    --output-file "$out" >/dev/null
  lh="$(grep -E '^LH:' "$out" | head -1 | cut -d: -f2 | tr -d '[:space:]')"
  lf="$(grep -E '^LF:' "$out" | head -1 | cut -d: -f2 | tr -d '[:space:]')"
  if [[ -z "${lh:-}" || -z "${lf:-}" || "$lf" -eq 0 ]]; then
    echo "ERROR: could not parse $file LH/LF from $out" >&2
    fail=1
    continue
  fi
  python3 - "$file" "$lh" "$lf" "$thr" <<'PY' || fail=1
import sys
name, lh, lf, thr = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
rate = 100.0 * lh / lf
print(f"{name} line coverage: {rate:.2f}% ({int(lh)} of {int(lf)}; floor {thr:g}%)")
if rate + 1e-9 < thr:
    print(f"ERROR: {name} coverage {rate:.2f}% is below floor {thr:g}%", file=sys.stderr)
    sys.exit(1)
PY
done < "$THRESHOLDS"

if [[ "$fail" -ne 0 ]]; then
  echo "Hub coverage gate failed." >&2
  exit 1
fi
echo "Hub coverage gate passed."

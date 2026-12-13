#!/bin/sh
# CIP-005B evidence: callgrind cases at --reps 1 and --reps 3, then parse_cg.py.
# usage: run_cases.sh [OUTDIR] [JOBS] [CASES_FILE]
# CASES_FILE defaults to cases.txt (full baseline). CI uses cases-ci.txt.
# Extra bench flags: ELEMCOUNT_BENCH_FLAGS (default --warm 0 for callgrind).
set -e
OUT=${1:-/tmp/cip005B}
JOBS=${2:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
CASES=${3:-$HERE/cases.txt}
BENCH_FLAGS=${ELEMCOUNT_BENCH_FLAGS:---warm 0}
mkdir -p "$OUT/cg"
# Drop blank lines and comments so CASES can carry a header.
filter_cases() {
  sed -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' "$1"
}
while IFS='|' read -r tag args; do
  for r in 1 3; do
    echo "valgrind --tool=callgrind --callgrind-out-file=$OUT/cg/${tag}_r$r.out $OUT/benchGPc_O0 $args --reps $r $BENCH_FLAGS >/dev/null 2>&1"
  done
done <<EOF | xargs -P "$JOBS" -I{} sh -c '{}'
$(filter_cases "$CASES")
EOF
while IFS='|' read -r tag args; do
  python3 -I "$HERE/parse_cg.py" "$OUT/cg/${tag}_r1.out" "$OUT/cg/${tag}_r3.out" 12
  echo
done <<EOF
$(filter_cases "$CASES")
EOF

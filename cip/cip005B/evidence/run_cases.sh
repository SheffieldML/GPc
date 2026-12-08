#!/bin/sh
# CIP-005B evidence: callgrind every case in cases.txt at --reps 1 and --reps 3,
# then print per-step element access by caller (see parse_cg.py).
# usage: cip/cip005B/evidence/run_cases.sh [OUTDIR] [JOBS]   (after build_O0.sh)
set -e
OUT=${1:-/tmp/cip005B}; JOBS=${2:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cg"
while IFS='|' read -r tag args; do
  for r in 1 3; do
    echo "valgrind --tool=callgrind --callgrind-out-file=$OUT/cg/${tag}_r$r.out $OUT/benchGPc_O0 $args --reps $r >/dev/null 2>&1"
  done
done < "$HERE/cases.txt" | xargs -P "$JOBS" -I{} sh -c '{}'
while IFS='|' read -r tag args; do
  python3 -I "$HERE/parse_cg.py" "$OUT/cg/${tag}_r1.out" "$OUT/cg/${tag}_r3.out" 12
  echo
done < "$HERE/cases.txt"

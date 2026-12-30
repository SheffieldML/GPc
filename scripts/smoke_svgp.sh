#!/usr/bin/env bash
# CIP-002A Phase 5: exercise ./svgp learn / display.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -x ./svgp ]]; then
  echo "ERROR: ./svgp missing; build with: make svgp" >&2
  exit 1
fi

DATA="${SVGP_SMOKE_DATA:-examples/sinc.svml}"
OUTDIR="${SVGP_SMOKE_OUT:-/tmp/svgp_smoke_$$}"
mkdir -p "$OUTDIR"
MODEL="$OUTDIR/sinc.model"

./svgp -v 1 -s 1 learn -M 5 '-#' 10 --batch 20 --natgrad-gamma 0.5 \
  --adam-lr 1e-2 -k rbf \
  "$DATA" "$MODEL"
./svgp -v 1 display "$MODEL"

# LQ natural-gradient step: the mode must survive the .model stream, and unknown modes fail.
./svgp -v 1 -s 1 learn -M 5 '-#' 10 --natgrad-linalg lq "$DATA" "$OUTDIR/sinc_lq.model"
./svgp -v 1 display "$OUTDIR/sinc_lq.model" > "$OUTDIR/display_lq.txt"
grep -q 'natgrad_linalg=lq' "$OUTDIR/display_lq.txt"
if ./svgp learn --natgrad-linalg qr "$DATA" "$OUTDIR/bad.model" < /dev/null > /dev/null 2>&1; then
  echo "ERROR: svgp accepted an unknown --natgrad-linalg mode" >&2
  exit 1
fi

# CIP-0067: start from the data, choose inducing points once, decay the step.
for start in variogram subset; do
  ./svgp -v 1 -s 1 learn -M 15 '-#' 20 --start "$start" --subset-size 50 --inducing-tol 1e-6 \
    --natgrad-gamma 0.1 --natgrad-final 0.01 --fix-inducing 1 --jitter-start 1e-8 \
    "$DATA" "$OUTDIR/sinc_$start.model" > "$OUTDIR/learn_$start.txt"
  grep -q '^Starting lengthscale' "$OUTDIR/learn_$start.txt"
  grep -q '^Chose [0-9]* inducing points' "$OUTDIR/learn_$start.txt"
  ./svgp -v 1 display "$OUTDIR/sinc_$start.model" > "$OUTDIR/display_$start.txt"
  grep -q 'jitter_start=1e-08' "$OUTDIR/display_$start.txt"
done
# Points chosen at the default lengthscale of 1 are too few once it shrinks: expect a warning.
awk 'BEGIN { for(i = 0; i < 100; i++) printf "%.6f 1:%.6f\n", sin(0.12 * i), i / 100 }' > "$OUTDIR/wave.svml"
./svgp -v 0 -s 1 learn -M 40 '-#' 100 --adam-lr 0.1 --inducing-tol 1e-6 \
  "$OUTDIR/wave.svml" "$OUTDIR/wave.model" > "$OUTDIR/learn_wave.txt"
grep -q '^Warning: the lengthscale fell' "$OUTDIR/learn_wave.txt"

for bad in "--start median" "--start subset --subset-size 1" "--natgrad-final 0.9" "--inducing-tol 2" \
  "--inducing weightspace --inducing-tol 1e-6" "--jitter-start 1"; do
  # shellcheck disable=SC2086
  if ./svgp learn $bad "$DATA" "$OUTDIR/bad.model" < /dev/null > /dev/null 2>&1; then
    echo "ERROR: svgp accepted $bad" >&2
    exit 1
  fi
done

echo "svgp smoke OK: $MODEL"

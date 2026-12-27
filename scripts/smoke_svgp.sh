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

echo "svgp smoke OK: $MODEL"

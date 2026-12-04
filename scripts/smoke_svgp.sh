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

echo "svgp smoke OK: $MODEL"

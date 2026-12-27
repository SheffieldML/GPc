---
id: "2026-12-27_svgp-natgrad-linalg-surfaces"
title: "Expose the CSvgp LQ natural-gradient mode in Python and the svgp CLI"
status: "Completed"
priority: "Medium"
created: "2026-12-27"
last_updated: "2026-12-27"
category: "features"
related_cips: ["001B", "002A"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- svgp
- lq
- python
- cli
---

# Task: Expose the CSvgp LQ natural-gradient mode in Python and the svgp CLI

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

`CSvgp::setNatGradLinalgMode(NatGradLQ)` (GPc PR 286) takes the natural-gradient step by LQ instead of forming and factorising the Gram matrix, which is more accurate when the noise is very low. It can only be selected from C++. The step size is already available as `natgrad_gamma` in Python and `--natgrad-gamma` in `./svgp`; the factorisation should be too.

Naming follows `sparse_linalg` / `--sparse-linalg`, the equivalent choice for the collapsed bound.

## Acceptance Criteria

- [x] `gpc.models.CSvgp` and `gpc.models.SVGP` take `natgrad_linalg="gram"|"lq"` and have a readable, writable `natgrad_linalg` property
- [x] `./svgp learn --natgrad-linalg gram|lq` selects the mode; `./svgp display` reports it
- [x] Unknown modes are refused on both surfaces with a message naming the valid ones
- [x] The default stays `gram`, with unchanged results
- [x] The mode survives Python `save` / `load`
- [x] Python tests show the option reaches the natural-gradient step and that LQ agrees with Gram at ordinary noise
- [x] `docs/numerics.md` and `docs/tutorials/svgp.md` describe both surfaces

## Implementation Notes

Accuracy at low noise is already tested in `testSvgp` through log|S|. Don't repeat it in Python through the ELBO: that comparison is dominated by rounding and depends on the BLAS (see PR 286).

Out of scope: changing the default, and exposing the mode on models that stack or embed `CSvgp` (`DeepGP`, SVI Bayesian GP-LVM).

## Related

- CIP: 001B (LQ factorisation), 002A (`CSvgp` and its surfaces)
- PRs: SheffieldML/GPc 286
- Documentation: `docs/numerics.md`, `docs/tutorials/svgp.md`

## Progress Updates

### 2026-12-27

Task created; work started on branch `svgp-natgrad-linalg-surfaces`.

Both surfaces implemented, with tests and documentation. `testSvgp`, the `svgp` smoke script and the Python suite pass.

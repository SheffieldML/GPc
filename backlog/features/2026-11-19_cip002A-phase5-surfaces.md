---
id: "2026-11-19_cip002A-phase5-surfaces"
title: "CIP-002A Phase 5: CLI, stream, Python façade hook, docs/tutorial"
status: "Completed"
priority: "Medium"
created: "2026-11-19"
last_updated: "2026-12-03"
category: "features"
related_cips: ["002A", "001D", "0014"]
owner: "Neil Lawrence"
dependencies: ["2026-11-19_cip002A-phase4-non-gaussian"]
tags:
- backlog
- svgp
- cli
- docs
---

# Task: CIP-002A Phase 5 — surfaces

## Description

Expose SVGP through CLI (`gp learn --approx svgp` or a dedicated binary), stream version for model I/O, a thin Python façade hook (CIP-001D), and a short tutorial. Parameter paths per CIP-0014.

## Acceptance Criteria

- [x] CLI trains a small Gaussian SVGP end-to-end
- [x] Stream round-trip preserves kernel, Z, β, and whitened \(q\)
- [x] Tutorial documents natgrad + Adam usage and the DTCVAR oracle

## Related

- CIP: 002A
- REQ: 0015

## Progress Updates

### 2026-11-19
Task created on CIP acceptance.

### 2026-11-19
Tutorial `docs/tutorials/svgp.md` landed. Remaining: CLI flag, stream I/O, Python façade hook.

### 2026-12-03
Phase 5 surfaces on `cip002A-phase5-surfaces`: dedicated `./svgp` CLI (`learn`/`display`), `CSvgp` `CStreamInterface` (`baseType=svgp`), `testSvgp` stream round-trip, `scripts/smoke_svgp.sh`, thin `gpc.models.CSvgp` pybind façade + `python/tests/test_csvgp.py`. Tutorial and `subset_checklist` updated. Distinct from CIP-004C `gpc.models.SVGP` (collapsed alias).

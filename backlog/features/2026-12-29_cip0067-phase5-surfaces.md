---
id: "2026-12-29_cip0067-phase5-surfaces"
title: "CIP-0067 Phase 5: Expose the SVGP start and step settings in Python, the CLI and docs"
status: "Completed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0067"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_cip0067-phase1-start", "2026-12-29_cip0067-phase2-pivoted-z", "2026-12-29_cip0067-phase3-steps-jitter"]
tags:
- backlog
- svgp
- inducing
---

# Task: CIP-0067 Phase 5: Expose the SVGP start and step settings in Python, the CLI and docs

## Description

Expose the new options on the `gpc` façade and the `svgp` command, and document when to use them. Defaults are unchanged; changing the default natural-gradient step is a separate decision.

## Acceptance Criteria

- [x] Façade options and tests
- [x] `svgp` flags, checked by the smoke script
- [x] `docs/numerics.md` and the SVGP tutorial updated

## Related

- CIP: 0067

## Progress Updates

### 2026-12-29

Task created when CIP-0067 was accepted.

Completed: `CSvgp` and `SVGP` options, `svgp` flags, smoke script, `docs/numerics.md` and the SVGP tutorial.

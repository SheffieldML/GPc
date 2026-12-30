---
id: "2026-12-29_cip0067-phase2-pivoted-z"
title: "CIP-0067 Phase 2: Choose inducing points once by pivoted Cholesky"
status: "Completed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0067"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_cip0067-phase1-start"]
tags:
- backlog
- svgp
- inducing
---

# Task: CIP-0067 Phase 2: Choose inducing points once by pivoted Cholesky

## Description

Add a `pivotedChol` overload that returns the pivots, and a function that selects inducing points from candidates at the starting parameters. Warn if the learned lengthscale ends well below the one used to choose them.

## Acceptance Criteria

- [x] `pivotedChol` overload returns pivots; existing behaviour unchanged
- [x] Selection stops at the tolerance or at the requested maximum
- [x] Works from `X` or from a given set of candidates, without forming an N x N matrix
- [x] Warning when the lengthscale has shrunk
- [x] Unit tests

## Related

- CIP: 0067

## Progress Updates

### 2026-12-29

Task created when CIP-0067 was accepted.

Completed: `CMatrix::pivotedChol` overload and `selectInducing`. At most 2,000 candidates are considered, chosen at random from larger sets. The warning is in the `gpc` façade and `svgp`.

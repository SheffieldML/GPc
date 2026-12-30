---
id: "2026-12-29_cip0067-phase4-evaluation"
title: "CIP-0067 Phase 4: Evaluate the SVGP start and step settings more widely"
status: "Completed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "infrastructure"
related_cips: ["0067"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_cip0067-phase1-start", "2026-12-29_cip0067-phase2-pivoted-z", "2026-12-29_cip0067-phase3-steps-jitter"]
tags:
- backlog
- svgp
- inducing
---

# Task: CIP-0067 Phase 4: Evaluate the SVGP start and step settings more widely

## Description

Phase 0 covered fixed inducing points, one or two inputs, RBF and Gaussian noise. Test a non-Gaussian likelihood first, then learned inducing points, ARD, Matern and more inputs.

## Acceptance Criteria

- [x] Non-Gaussian likelihood
- [x] Learned inducing points
- [x] ARD and more than two inputs
- [x] Matern 3/2
- [x] Results recorded in the CIP, with a decision on reopening the active set

## Related

- CIP: 0067

## Progress Updates

### 2026-12-29

Task created when CIP-0067 was accepted.

Completed; see Phase 4 results in the CIP. The active set is not reopened. An early version of the script left out the probit likelihood's bias when scoring; the recorded probit results are from the corrected script.

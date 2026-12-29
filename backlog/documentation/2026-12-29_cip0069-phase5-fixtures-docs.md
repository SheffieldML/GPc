---
id: "2026-12-29_cip0069-phase5-fixtures-docs"
title: "CIP-0069 Phase 5: shared gradient fixtures and documentation"
status: "Ready"
priority: "Low"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "documentation"
related_cips: ["0069"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_cip0069-phase3-natural-gradients", "2026-12-29_cip0069-phase4-svgp-gradients"]
tags:
- backlog
- python
- gradients
- fixtures
---

# Task: CIP-0069 Phase 5: shared gradient fixtures and documentation

## Description

Record values and natural-unit gradients as fixtures that GPy2 can use (rule 8 of `docs/target-architecture.md`), and document the two views.

## Acceptance Criteria

- [ ] Fixtures for dense, sparse and SVGP models, with data, parameters, objective and gradients by name
- [ ] `docs/param-paths.md` and `docs/python-facade.md` describe both views, their signs and their coordinates
- [ ] The `ParameterTree` row of the GPy 1.20 capability matrix is updated

## Implementation Notes

Record gradients by stored value, not reduced by ties, so they do not depend on how GPy2 represents ties.

## Related

- CIP: 0069

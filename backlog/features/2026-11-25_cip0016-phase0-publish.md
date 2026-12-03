---
id: "2026-11-25_cip0016-phase0-publish"
title: "CIP-0016: Phase 0: publish gp-scuderia"
status: "Completed"
priority: "High"
created: "2026-11-25"
last_updated: "2026-12-03"
category: "features"
related_cips: ["0016"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- interop
- gp-scuderia
---

# Task: CIP-0016 Phase 0: publish gp-scuderia

## Description

Fix `gh` authentication (`gh auth login -h github.com`), create `SheffieldML/gp-scuderia`, push, add CI running `scripts/validate.py`, tag schema 0.1 draft. Local scaffold, strict schema, 11-type registry, two goldens and four negative fixtures are done.

## Acceptance Criteria

- [x] `SheffieldML/gp-scuderia` exists and is the shared schema/registry/golden home
- [x] Schema 0.1, type registry and YAML/JSON goldens are in active use by GPc and other adapters

## Related

- CIP: 0016
- Requirement: 000A

## Progress Updates

### 2026-11-25
Task created with Ready status on acceptance of CIP-0016.

### 2026-12-03
Marked Completed: the repo is published and far beyond the original scaffold (multi-framework CI, VI/INLA/latent/deep tiers). Remaining publish polish lives in gp-scuderia's own backlog, not as a GPc blocker.

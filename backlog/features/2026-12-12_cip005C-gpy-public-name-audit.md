---
id: "2026-12-12_cip005C-gpy-public-name-audit"
title: "CIP-005C: GPy 1.16 public-name parity audit"
status: "Completed"
priority: "Medium"
created: "2026-12-12"
last_updated: "2026-12-12"
category: "features"
related_cips: ["005C"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- api
- public-names
- parity
---

# Task: CIP-005C — GPy 1.16 public-name parity audit

## Description

As CIP-005C Wave 2 lands, `gpc` has gained most of the core GP models GPy 1.16 offers. This task audits every public name that GPy exposes under `gpy.models.*`, `gpy.kern.*`, `gpy.likelihoods.*`, and `gpy.inference.*` and checks whether `gpc` has an equivalent (identical name, compatible signature, or documented alias).

The goal is a triage table: **Present** / **Alias** / **Thin-wrapper** / **Missing** / **Out-of-scope** for each GPy name, so Wave 3 (or later) can be scoped precisely.

## Acceptance Criteria

- [x] Enumerate all GPy 1.16 public names in `models`, `kern`, `likelihoods`, `inference` submodules (or equivalent docs/changelog)
- [x] For each, classify as Present / Alias / Thin-wrapper / Missing / Out-of-scope in `docs/gpy-116-capability-matrix.md`
- [x] `docs/gpy-116-capability-matrix.md` updated with fresh date and audit columns
- [x] Any "Missing" items with realistic demand spawn child backlog tasks or CIPs
- [x] Review passes `./whats-next` with no newly introduced YAML frontmatter issues

## Implementation Notes

- Use `python -c "import gpy; print(dir(gpy.models))"` on a GPy 1.16 install to get the ground-truth list; alternatively parse GPy 1.16 release notes / API docs
- Cross-reference `gpc/__init__.py`, `gpc/models.py`, `gpc/kern.py`, `gpc/likelihoods.py` for the gpc side
- Priority names from CIP-005C umbrella: SparseGP{Regression,Classification}, SVGP, {Bayesian,Sparse}GPLVM, EP/Laplace knobs, multi-output, heteroscedastic

## Related

- CIP: 005C (umbrella)
- Docs: `docs/gpy-116-capability-matrix.md`

## Progress Updates

### 2026-12-12

Task created as Wave 2 close-out action — gap table now includes Wave 2 items; this task formalises the full audit before Wave 3 is scoped.

### 2026-12-12 (completed)

Matrix refreshed for ESS multi-class, Windows wheels Closed, release idioms / CIP-0060, Emukit deferred to REQ-0026. Remaining intentional gaps: ParameterTree (CIP-005F / nongoal until 0.1.0).

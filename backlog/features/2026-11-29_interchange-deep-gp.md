---
id: "2026-11-29_interchange-deep-gp"
title: "Expose CDeepGp through the interchange: read, bound and frozen noise"
status: "Proposed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0016"]
owner: "Neil Lawrence"
dependencies: ["2026-11-27_interchange-latent-bound-psi"]
tags:
- backlog
- interchange
- deep-gp
- gp-scuderia
---

# Task: Expose CDeepGp through the interchange

> Driven by gp-scuderia CIP-0008 (deep GP comparison tier), step 4. GPc is the reference implementation: it is the only package that supports frozen hidden-layer noise, so it is the only one that can be checked deterministically. The wire format (`models.deep_gp` extending the `inference: vi` block) is defined in gp-scuderia and is not final until its `variational-and-mcmc` prerequisite lands.

## Description

Read a `models.deep_gp` document into a `CDeepGp`, and expose `bound()` (the doubly stochastic ELBO) and a frozen-noise variant that takes the hidden-layer noise tensor through `setFrozenEps`. Bind both in `python/gpc` as `gpc.interchange.bound(model)` and `gpc.interchange.bound(model, eps=...)`.

## Acceptance Criteria

- [ ] A one-layer deep GP document yields a bound equal to the `dtcvar` log likelihood of the matching sparse GP (gp-scuderia check `deep_one_layer_is_sparse`)
- [ ] A two-layer document with a frozen noise tensor gives a deterministic ELBO that reproduces the gp-scuderia golden to ordinary tolerance
- [ ] Without a noise tensor the ELBO is a Monte Carlo estimate and the number of samples is part of the result
- [ ] Per-layer kernels, inducing inputs and widths round trip through the stream
- [ ] A malformed document raises `InterchangeError`

## Implementation Notes

Use the same K_uu jitter (1e-6) as the other interchange paths, or the golden will not match at tolerance (the lesson from the GP-LVM bound). Check the noise tensor layout against `setFrozenEps` (rows are batch times samples) before fixing the wire shape in gp-scuderia. Do not start until the wire format is settled there.

## Related

- CIP: 0016 (interchange)
- gp-scuderia: `cip/cip0008.md`, backlog `2026-11-29_deep-gp-gpc-adapter`
- GPc deep GP work: CIP-0043 Phase 3 (ReLU in the deep GP) is independent

## Progress Updates

### 2026-11-29
Task created with Proposed status.

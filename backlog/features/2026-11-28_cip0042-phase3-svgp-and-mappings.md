---
id: "2026-11-28_cip0042-phase3-svgp-and-mappings"
title: "SVGP mean functions and remaining mappings"
status: "Proposed"
priority: "Medium"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0042"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0042-phase1-cmean-dense-ftc"]
tags:
- backlog
- mean-function
- gpy
---

# Task: SVGP mean functions and remaining mappings

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

`CSvgp` mean at the data (or minibatch) and at Z, with gradients to the mean parameters and to Z via `gradX`. Add `CCompoundMean`, `CKernelMean`, `CMlpMean`, `CPiecewiseLinearMean`.

## Acceptance Criteria

- [ ] SVGP objective agrees with GPy on a fixed minibatch
- [ ] `checkGradients` passes for every new mapping, including `gradX`
- [ ] `CMlpMean`, `CKernelMean`, `CPiecewiseLinearMean` match GPy forward values
- [ ] Minibatch step cost is unchanged in N

## Implementation Notes

Whitened parameterisation: q(u) is centred on mu(Z). GPy reference: `inference/latent_function_inference/svgp.py` (`prior_mean_u`, `prior_mean_f`, `dL_dmfX`, `dL_dmfZ`).

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

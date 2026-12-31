---
id: "2026-12-30_ard-scales-transformed-twice"
title: "ARD input scales are given their transform twice in MRD and deep GPs"
status: "Proposed"
priority: "High"
created: "2026-12-30"
last_updated: "2026-12-30"
category: "bugs"
related_cips: ["0018", "0041", "0043"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernels
- ard
- mrd
- deepgp
---

# Task: ARD input scales are given their transform twice in MRD and deep GPs

## Description

The ARD kernels (`rbfard`, `mlpard`, `reluard` and others) add a sigmoid transform for each input scale in `setInitParam()`. Their constructors call it, so calling it again adds a second one. The starting value 0.5 then maps to minus infinity, and training follows the wrong path.

Copying a kernel drops the duplicate, so most models are unaffected. These keep the kernel they are given:

- Python `MRD` and `DeepGPLVM` (`makeMrdViewKern` in `python/src/wrap_gplvm.cpp`)
- Python `DeepGP` with `rbfard`, `mlpard` or `reluard` (`python/src/wrap_deepgp.cpp`)
- `deepgp` with `reluard`

On two synthetic views (N=40, Q=3, 200 SCG iterations) `CMrd` starts at a bound of -490.1 in both cases. It reaches 5.3 with the scales set up twice and 36.9 with them set up once.

`svgp` and `CSvgp` were briefly affected on the CIP-0067 branch and are fixed there.

## Acceptance Criteria

- [ ] Calling `setInitParam()` again leaves one transform per parameter, for every ARD kernel
- [ ] A test covers each ARD kernel, and one trains `MRD` and `DeepGP` with ARD
- [ ] Changed results are compared with GPy, and the changelog says that they change

## Related

- CIPs: 0018, 0041, 0043

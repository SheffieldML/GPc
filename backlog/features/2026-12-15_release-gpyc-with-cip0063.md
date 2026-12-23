---
id: "2026-12-15_release-gpyc-with-cip0063"
title: "Cut GPyc wheel including CIP-0063 TranscriptionRegulation"
status: "Completed"
priority: "High"
created: "2026-12-15"
last_updated: "2026-12-23"
category: "features"
related_cips: ["0063", "0060"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- release
- gpyc
- cip0063
- wheels
---

# Task: Cut GPyc wheel including CIP-0063 TranscriptionRegulation

## Description

CIP-0063 closed on `main` (2026-12-14) with Python
`TranscriptionRegulation` / `transcription_mcmc`. PyPI `GPyc==0.1.0` was cut
2026-12-13 and does **not** include that façade. SheffieldML/notebook CIP-000C
cannot execute `transcription_p53_nips2008.ipynb` against the published pin.

Ship a post-0.1.0 build so tutorial CI and Colab can install a real wheel
(not a GitHub source tree).

## Acceptance Criteria

- [x] Version decision recorded: prefer **`0.1.1rc1` on TestPyPI** then
      **`0.1.1` on PyPI** (alpha `0.1.1a1` acceptable if that matches current
      cadence)
- [x] Wheel exports `gpc.models.TranscriptionRegulation` and
      `gpc.inference.transcription_mcmc`
- [x] manylinux / macOS / Windows cp310–cp313 artifacts as for 0.1.0
- [x] Release notes cite CIP-0063 / REQ-0027
- [x] Notify notebook CIP-000C backlog to unskip the p53 tutorial

## Implementation Notes

**Why not GitHub installs for notebooks?** GPyc is a compiled extension.
`pip install git+https://github.com/SheffieldML/GPc` in Actions/Colab needs
compilers, OpenBLAS, and long builds; it is a poor special-case for one
tutorial. TestPyPI rc or PyPI 0.1.1 keeps the existing pin workflow.

Align with CIP-0060 release-validation checklist where applicable.

## Related

- CIP-0063 (Closed); REQ-0027
- Notebook backlog: `2026-12-15_enable-transcription-p53-after-gpyc-release`
- CIP-0060 release validation

## Progress Updates

### 2026-12-22

Version set to `0.1.1rc1`; `python/README.md` lineage lists everything
Python-visible since 0.1.0 (CIP-0063, 0062, 005F, 0061, 0065, 0027 follow-on,
EP rank-1). A local GCC/libstdc++ build failed three `test_transcription`
tests (`TranscriptionRegulation.sample()` returning `std::vector<std::string>`
without `pybind11/stl.h` in `wrap_transcription.cpp`); fixed on
`fix-transcription-stl-caster`, which this release branch builds on. Full
Python suite: 536 passed, 1 skipped. Next: merge fix and bump, run
`publish-wheels` to TestPyPI, smoke-install, then `0.1.1` to PyPI.

### 2026-12-15

Gap confirmed: `v0.1.0` predates CIP-0063 close; attribute missing from PyPI
0.1.0 / a13 / a14 wheels; present on `main`.

### 2026-12-23

`0.1.1rc1` published to TestPyPI (workflow run 51189113864; 12 wheels, cp310-cp313 on
macOS arm64, manylinux x86_64, Windows). Smoke install on macOS 3.11 exposes
`gpc.models.TranscriptionRegulation` and `gpc.inference.transcription_mcmc`.
Version bumped to `0.1.1` and root `README.md` updated; next is dispatching
`publish-wheels` with target `pypi`, then notifying the notebook CIP-000C task.

`GPyc==0.1.1` is on PyPI: 12 wheels, cp310-cp313 on macOS arm64, manylinux
x86_64 and Windows. A clean Python 3.11 venv installing `GPyc==0.1.1` from PyPI
imports `gpc.models.TranscriptionRegulation` and
`gpc.inference.transcription_mcmc`. The `python/README.md` lineage entry cites
CIP-0063 and REQ-0027. The notebook CIP-000C task has moved its pin to
`GPyc==0.1.1` and dropped the p53 skip (SheffieldML/notebook#67). The default
sensitivity prior found during that work merged as #276. Completed.

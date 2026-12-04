---
author: "Neil Lawrence"
created: "2026-11-18"
id: "001F"
last_updated: "2026-12-04"
status: "Closed"
compressed: true
related_requirements: ["0010"]
related_cips: ["0009", "0013", "001D", "001E", "0025", "0041"]
tags:
- cip
- concurrency
- threading
- documentation
- rng
- blas
- python
- infrastructure
title: "L2/L3 concurrency contract: docs, RNG hygiene, BLAS nesting"
---

# CIP-001F: L2/L3 concurrency contract: docs, RNG hygiene, BLAS nesting

> CIPs describe HOW to achieve requirements (WHAT). This CIP implements [REQ-0010](../requirements/req0010_documented-concurrency-contract.md). It extends the L1 note from [CIP-0009](./cip0009.md) without reopening that closed CIP. [CIP-001D](./cip001D.md) / [CIP-001E](./cip001E.md) consume the contract for Python docs and GIL policy. L4 intra-eval parallelism ([CIP-0025](./cip0025.md); was CIP-0013 P7) stays orthogonal.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-04 review)
- [x] In Progress - Actively being implemented
- [x] Implemented - Work complete, awaiting verification
- [x] Closed - Verified and complete (2026-12-04)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Publish and enforce a **process-level concurrency contract**: keep one model graph single-threaded; allow independent instances once process globals are named and made safe or documented; state BLAS nesting rules; align the Python façade. Do **not** make a single `CGp` reentrant or mutexed.

**Which requirements?** [REQ-0010](../requirements/req0010_documented-concurrency-contract.md).

## Motivation

[CIP-0009](./cip0009.md) closed with explicit caches and the rule “one model instance remains single-threaded” in [docs/numerics.md](../docs/numerics.md). That is the correct L1 baseline for a library that stores factorisations in `mutable` members for `const` `COptimisable` entry points.

Climbing further toward “same instance, many threads” would fight Flexibility Without a Performance Tax and the cache protocol. The useful next rung is L2/L3:

1. **Document** multi-instance and BLAS nesting rules where users of C++ and `gpc` will see them.
2. **Name** process-global mutable state — especially `ndlutil`’s static Mersenne Twister — so “two models on two threads” is not a silent RNG race.
3. **Harden** with `thread_local` RNG (Mersenne state **and** Box-Muller spare).

Without that, CIP-001D users and parallel experiment drivers will assume either too little (“never use threads”) or too much (“models are fine, OpenBLAS will sort itself”).

## Accept decision (2026-12-04)

Accepted as HOW for REQ-0010 (do not reframe as a new requirement). Amendments:

1. **Freshness.** [CIP-0025](./cip0025.md) (L4) and [CIP-0041](./cip0041.md) (`gpc.set_num_threads`) already landed; BLAS nesting prose largely lives in [docs/build-and-ci.md](../docs/build-and-ci.md). Docs work is assemble + complete the normative L2/L3 contract in numerics, not invent nesting from scratch.
2. **RNG completeness.** Prefer `thread_local` for Mersenne `mt`/`mti` **and** the Box-Muller spare used by `randn`. Document per-thread `init_genrand`. Fall back to process-global “do not race” only on a concrete portability block.
3. **Owner-thread assert demoted.** Debug `thread::id` on models is a non-goal for Close (REQ-0010 already allows docs + RNG alone). Do not block on asserts across `CGp` / `CSvgp` / `CDeepGp`.

## Detailed Description

### Standards ladder (this CIP’s scope)

| Level | Meaning | This CIP |
|-------|---------|----------|
| L1 | One instance, one thread (documented) | Already done (CIP-0009); keep |
| L2 | Process contract: multi-instance rules, named globals, BLAS nesting | **In scope** |
| L3 | Make L2 true (`thread_local` RNG; document Python GIL) | **In scope** |
| L4 | Parallelism inside one evaluation | **Out of scope** → [CIP-0025](./cip0025.md) (Closed) |
| L5 | Same-instance concurrent / mutexed API | **Rejected** |

### Contract text (normative intent)

Published in [docs/numerics.md](../docs/numerics.md):

1. **One live model graph, one thread.**
2. **Independent instances** with separate kernels under RNG/BLAS rules.
3. **RNG.** `thread_local` Mersenne + Box-Muller; per-thread `init_genrand`.
4. **BLAS nesting.** App threads ⇒ one BLAS thread.
5. **Python.** Not free-threaded; GIL held across `optimize`.

### Implementation choices

**Done:**

- Normative L2/L3 contract in numerics.md; pointers from README, `python/README.md`, python-facade.md.
- `thread_local` Mersenne `mt`/`mti` and Box-Muller spare in `ndlutil.cpp` (state removed from header).
- Two-thread smoke in `testNdlutil`.

**Rejected / non-goals:** mutexed APIs; owner-thread assert; multi-thread stress of one `CGp` in CI.

## Implementation Plan

1. **Docs (L2)** — done.
2. **RNG (L3)** — done (`thread_local`; no portability block).
3. **Close gate** — REQ-0010 Validated; compressed into numerics.md.

## Backward Compatibility

- Default single-threaded CLI and tests unchanged.
- `thread_local` RNG may change cross-thread reproducibility (previously a race); same-thread seeded sequences match.
- No `.model` stream or public API signature changes.
- Python: documenting GIL stay-held matches current CIP-001D bindings.

## Testing Strategy

- Existing matio / unit suites stay green (single-threaded).
- `testNdlutil`: same-thread reseed reproduces `randn`/`rand`; two threads each `init_genrand` and draw without crash; first draws differ across seeds.

## Related Requirements

- [REQ-0010](../requirements/req0010_documented-concurrency-contract.md) — primary (**Validated**).

## Implementation Status

- [x] Numerics + README + python README + python-facade contract text
- [x] RNG policy implemented (`thread_local` Mersenne + Box-Muller)
- [x] Owner-thread assert abandoned as Close non-goal (Accept amendment)
- [x] CIP-001D/001E doc pointers (GIL / package README)
- [x] REQ-0010 criteria satisfied; CIP Closed

## References

- [CIP-0009](./cip0009.md) — cache protocol; L1 single-threaded instance
- [docs/numerics.md](../docs/numerics.md) — L2/L3 contract home
- [CIP-0025](./cip0025.md) — L4 intra-eval parallelism (Closed)
- [CIP-0041](./cip0041.md) — `gpc.set_num_threads` (Closed)
- [CIP-001D](./cip001D.md) / [CIP-001E](./cip001E.md) — Python façade and GIL callback notes
- OpenBLAS USAGE: multi-threaded applications should set `OPENBLAS_NUM_THREADS=1`

---
author: "Neil Lawrence"
created: "2026-11-18"
id: "001F"
last_updated: "2026-12-04"
status: "Accepted"
compressed: false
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
- [ ] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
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

Publish roughly:

1. **One live model graph, one thread.** Do not call likelihood, gradient, predict, or mutate params/data on the same `CGp` / `CGplvm` / `CSvgp` / `CDeepGp` (or a kernel that holds mutable evaluation scratch shared by that model) from multiple threads.
2. **Independent instances.** Separate models with **separate** kernel (and noise) objects may be used on different threads once RNG and BLAS rules below hold. Do not share a `CKern*` that owns mutable workspaces across models used concurrently.
3. **RNG.** `ndlutil` random helpers use `thread_local` generator and Box-Muller state. `init_genrand` seeds the calling thread and resets that thread’s Box-Muller spare. Concurrent `rand` / `randn` / `randperm*` across threads is safe; streams are independent, not a shared counter.
4. **BLAS nesting.** If the application already uses multiple threads, set the BLAS to one thread (`OPENBLAS_NUM_THREADS=1`, `gpc.set_num_threads(1)`, or vendor equivalent), matching [docs/build-and-ci.md](../docs/build-and-ci.md). Do not nest OpenBLAS threads under app threads without measurement.
5. **Python (`gpc`).** One wrapped model is not free-threaded. Keep the GIL across `optimize` unless a later change proves release-safe under this contract. Document that in `python/README.md` and [docs/python-facade.md](../docs/python-facade.md).

### Implementation choices

**Preferred (small):**

- Expand [docs/numerics.md](../docs/numerics.md) concurrency subsection from L1 to L2/L3; link from root README and `python/README.md`.
- `thread_local` for Mersenne `mt` / `mti` and Box-Muller spare in `ndlutil` (move state out of the header into `ndlutil.cpp`).
- Owner-thread assert: **non-goal** (Accept amendment).

**Rejected:**

- `std::mutex` around `logLikelihood` / `updateG`.
- Removing `mutable` caches solely for threading (needs `COptimisable` const redesign; CIP-0009 deferred that).
- Folding this into CIP-0013 P7 or reopening CIP-0009.
- Requiring a multi-thread stress suite in CI (cheap two-thread RNG smoke only).

### Tenet trade-offs

- **Assert and Verify**: document invariants; do not ship silent races as “undefined.”
- **Flexibility Without a Performance Tax**: keep per-instance mutable caches; no locks on the hot path.
- **Ecosystem interoperability**: Python and OpenBLAS users get the same nesting story libraries like Eigen/OpenBLAS already expect.

### Cross-links for consumers

- **CIP-001D / 001E**: cite this contract for GIL stay-held default and package README; do not re-specify C++ RNG here.
- **CIP-0025 / CIP-0041**: L4 and façade BLAS thread control already shipped; this CIP owns the process safety contract that those features must respect.

## Implementation Plan

1. **Docs (L2)** — normative five bullets in numerics.md; README + python README + python-facade pointers.
2. **RNG (L3)** — `thread_local` Mersenne + Box-Muller; document per-thread seed; two-thread smoke in `testNdlutil`.
3. **Close gate** — REQ-0010 acceptance criteria; compress into numerics.md; `compressed: true`.

## Backward Compatibility

- Default single-threaded CLI and tests unchanged.
- `thread_local` RNG may change cross-thread reproducibility (previously a race); same-thread seeded sequences should match.
- No `.model` stream or public API signature changes required.
- Python: documenting GIL stay-held is compatible with current CIP-001D bindings.

## Testing Strategy

- Existing matio / unit suites stay green (single-threaded).
- Same-thread: `init_genrand(s)` then draws; re-seed; draws match.
- Two threads: each `init_genrand` and draw without crashing; document independent streams.
- No requirement to race two threads on one `CGp` in CI.

## Related Requirements

- [REQ-0010](../requirements/req0010_documented-concurrency-contract.md) — primary.
- Touches consumers of [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md) documentation only; does not replace CIP-001D.

## Implementation Status

- [ ] Numerics + README + python README + python-facade contract text
- [ ] RNG policy implemented (`thread_local` Mersenne + Box-Muller)
- [x] Owner-thread assert abandoned as Close non-goal (Accept amendment)
- [ ] CIP-001D/001E doc pointers (GIL / package README)
- [ ] REQ-0010 criteria satisfied; CIP Closed

## References

- [CIP-0009](./cip0009.md) — cache protocol; L1 single-threaded instance
- [docs/numerics.md](../docs/numerics.md) — current L1 note
- [CIP-0025](./cip0025.md) — L4 intra-eval parallelism (Closed)
- [CIP-0041](./cip0041.md) — `gpc.set_num_threads` (Closed)
- [CIP-001D](./cip001D.md) / [CIP-001E](./cip001E.md) — Python façade and GIL callback notes
- OpenBLAS USAGE: multi-threaded applications should set `OPENBLAS_NUM_THREADS=1`

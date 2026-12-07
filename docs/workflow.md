# Maintainer workflow

How planning artefacts relate to day-to-day work on GPc.

**Design**: [CIP-0007](../cip/cip0007.md) · tenets under `tenets/gpc/`

## Layers

| Layer | Location | Role |
| --- | --- | --- |
| WHY | `tenets/gpc/` | Design principles (combined export: `tenets/vibesafe-tenets.md`) |
| WHAT | `requirements/` | Testable requirements (REQ-0001–0004) |
| HOW | `cip/` | Code Improvement Plans (hex ids: `cip0001.md`, …) |
| DO | `backlog/` | Dated tasks linked to CIPs |
| DOCUMENT | `docs/` + [README](../README.md) | Compressed outcomes for maintainers and users |
| TUTORIALS | [`docs/tutorials/`](tutorials/) | Native CLI/demo tutorials (CIP-0015 Stage 1 + BGPLVM/MRD links) |
| OPTIMISERS | [`docs/optimisers.md`](optimisers.md) | `-#` / max_iters vs GPy L-BFGS and SCG |
| PYTHON | [`docs/python-facade.md`](python-facade.md) · [`python/README.md`](../python/README.md) | `gpc` façade decisions ([CIP-001D](../cip/cip001D.md) / [CIP-002F](../cip/cip002F.md)); install recipes |
| BGPLVM | [`docs/tutorials/bgplvm_oil100.md`](tutorials/bgplvm_oil100.md) · [bgplvm_svi](tutorials/bgplvm_svi.md) | Collapsed `./bgplvm` ([CIP-0017](../cip/cip0017.md)); uncollapsed SVI ([CIP-0030](../cip/cip0030.md)) |
| MRD | [`docs/tutorials/mrd.md`](tutorials/mrd.md) | `demo_mrd` / `CMrd` ([CIP-0018](../cip/cip0018.md)) |
| SVGP / Deep GP | [`docs/tutorials/svgp.md`](tutorials/svgp.md) · [`docs/deepgp.md`](deepgp.md) | Uncollapsed `CSvgp` ([CIP-002A](../cip/cip002A.md)); `CDeepGp` ([CIP-0035](../cip/cip0035.md)) |
| MEAN | [`docs/mean-functions.md`](mean-functions.md) | `CMean` / `gpc.mappings` ([CIP-0042](../cip/cip0042.md)) |
| INTERCHANGE | `gpc.interchange` · `gp import` / `gp export` · `gp-scuderia` | Shared JSON/YAML wire ([CIP-0016](../cip/cip0016.md) Closed on GPc; peer adapters external) |

## Day-to-day

1. Run `./whats-next` (or the vibesafe `whats_next.py` against this tree) for status and suggested next steps.
2. Validate structure: `validate_vibesafe_structure.py` (requirement statuses use `Validated`, not `Completed`).
3. Substantial changes: write or update a CIP first; name branches `cipXXXX-…`; reference the CIP in commits.
4. After a CIP is Closed, compress durable decisions into the targets in [`.vibesafe/documentation.yml`](../.vibesafe/documentation.yml), then set `compressed: true` in the CIP frontmatter.
5. Before Closing a CIP that adds native library surface: name which Coverage binaries exercise it (and wire them if needed); see [Closed-CIP Coverage wiring](build-and-ci.md#closed-cip-coverage-wiring-cip-0054-phase-3) in `docs/build-and-ci.md`.
6. User-facing build/test commands stay in the README; rationale and numerics policy live under `docs/`.

## Documentation system

Plain Markdown under `docs/`. No Sphinx/MkDocs requirement yet. If the maintainer guide set grows or hosted HTML is needed, revisit the `system` field in `.vibesafe/documentation.yml`.

## Dead-code policy

Do not leave unreachable tails after `throw`/`return`, empty stub bodies, or large commented-out archives that git history already preserves. Prefer a one-line pointer to a CIP (or backlog item) over commented-out implementations. Intentional `NotImplementedError` stubs that define API surface may remain; cover them with expect-throw tests rather than deleting them.

## Closed CIP compression

After Closed, durable decisions land under `docs/` per [`.vibesafe/documentation.yml`](../.vibesafe/documentation.yml). Batch checklists:

- [compression-checklist-0001-0006.md](./compression-checklist-0001-0006.md)
- [compression-checklist-000E-002F.md](./compression-checklist-000E-002F.md)
- [compression-checklist-0027-0034.md](./compression-checklist-0027-0034.md)
- [compression-checklist-000A-0052.md](./compression-checklist-000A-0052.md) (2026-12-04)

Set `compressed: true` in CIP frontmatter once the checklist is done. Run `./whats-next --compression-check` to list remaining Closed CIPs.

## Modernization sequence (hygiene)

CIP-0008–000B landed after the CIP-0001–0007 stabilization pass:

1. [CIP-0008](../cip/cip0008.md) — `CMatrix` Rule of Five ownership — **Closed** (compressed into [numerics.md](./numerics.md))
2. [CIP-0009](../cip/cip0009.md) — explicit GP / GPLVM cache invalidation — **Closed**
3. [CIP-000A](../cip/cip000A.md) — `unique_ptr` for compound/tensor kernel components — **Closed**
4. [CIP-000B](../cip/cip000B.md) — dead paths and contradicting comments — **Closed** (policy above)

Open CI follow-ons: [CIP-0021](../cip/cip0021.md) (In Progress — Phase 1 soak). [CIP-0054](../cip/cip0054.md) Closed (#216/#218/#219 — gcov parity, `CGp.cpp` ≥95%, hub floors, Closed-CIP Coverage wiring). [CIP-0039](../cip/cip0039.md) Closed (#215). Concurrency L2/L3 closed in [CIP-001F](../cip/cip001F.md).

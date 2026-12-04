# Compression Checklist: CIP-000A–0052 (batch)

**CIPs**: [000A](../cip/cip000A.md)–[001B](../cip/cip001B.md) cohort still open · [0022](../cip/cip0022.md) · [0025](../cip/cip0025.md)–[002E](../cip/cip002E.md) · [002A](../cip/cip002A.md) · [0030](../cip/cip0030.md)–[0052](../cip/cip0052.md) (46 Closed, previously `compressed: false`)  
**Type**: Guides / numerics / infrastructure / Python façade / deep GP  
**Closed**: 2026-11-20 … 2026-12-03  
**Compression date**: 2026-12-04  
**Spec**: [`.vibesafe/documentation.yml`](../.vibesafe/documentation.yml)

## Pre-Compression Review

- [x] Read Closed CIP titles and summaries; sampled Implementation Status / OUTCOME notes
- [x] Key decisions identified (ownership, sparse LQ, SVGP/DeepGP, façade naming, CI tiers, tying)
- [x] Requirements noted (REQ-0002, 0005–0008, 000D–000E, 0013–001F, 001A–001C)
- [x] Consulted documentation.yml targets (`docs/`, `numerics.md`, `build-and-ci.md`, `workflow.md`)

## Documentation Updates

- [x] [docs/numerics.md](numerics.md) — ARD/imports (000C); sparse PPA (0026); SVGP (002A); design CIP header
- [x] [docs/build-and-ci.md](build-and-ci.md) — CIP-002E trigger tiers; Actions table; `svgp`/`deepgp` smoke
- [x] [docs/python-facade.md](python-facade.md) — models/naming (`CSvgp` vs `SVGP`); likelihood zoo; CIP-004C–0052 pointers
- [x] [docs/deepgp.md](deepgp.md) — Limits refreshed (0040/0041/003D/003E/0049 Closed); design CIP list
- [x] [docs/param-paths.md](param-paths.md) — CIP-0050 path-based tying
- [x] [docs/optimisers.md](optimisers.md) — Adam/SVGP + HMC
- [x] [docs/target-architecture.md](target-architecture.md) — GPc-today table and CIP map
- [x] [docs/workflow.md](workflow.md) — compression index; hygiene sequence statuses; SVGP/DeepGP/mean rows
- [x] Existing specialised pages already held durable content: [coregionalize.md](coregionalize.md) (000D), [mean-functions.md](mean-functions.md) (0042), tutorials under `docs/tutorials/`
- [x] Set `compressed: true` on all 46 CIPs listed by `./whats-next --compression-check`

## Cohort map (where the HOW lives)

| Cohort | Primary docs |
|---|---|
| 000A–000C, 000F, 0011, 001B, 0025–0026 | [numerics.md](numerics.md) / [build-and-ci.md](build-and-ci.md) |
| 000D | [coregionalize.md](coregionalize.md) |
| 0017–0018, 0022, 0030 | tutorials + [workflow.md](workflow.md) |
| 002B, 002D, 002E | [build-and-ci.md](build-and-ci.md) |
| 002A, 0031, 0035–003F, 0040–0041, 0043, 0045–0046, 0049 | [numerics.md](numerics.md) · [deepgp.md](deepgp.md) · [tutorials/svgp.md](tutorials/svgp.md) |
| 0036–003A, 003E, 004C–0052 | [python-facade.md](python-facade.md) · [param-paths.md](param-paths.md) · [optimisers.md](optimisers.md) |
| 0042, 0044, 0048 | [mean-functions.md](mean-functions.md) · tutorials / REQ pages |

## Traceability

Docs pages link back to source CIPs. CIP frontmatter retains `related_requirements` / `related_cips`. This checklist is the batch DOCUMENT step for the 2026-12-04 compression sweep.

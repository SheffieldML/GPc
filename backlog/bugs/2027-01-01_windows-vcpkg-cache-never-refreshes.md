---
id: "2027-01-01_windows-vcpkg-cache-never-refreshes"
title: "Windows CI rebuilds OpenBLAS on every run because the vcpkg cache never refreshes"
status: "Completed"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "bugs"
related_cips: ["0055"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- windows
- wheels
- ci
- cache
---

# Task: Refresh the Windows vcpkg cache when the runner image changes

## Description

Since 2026-12-16 every Windows wheel run has rebuilt OpenBLAS, LAPACK and the
other vcpkg packages. The vcpkg step went from 13–24 seconds to 16–29 minutes.

The change coincides with the `windows-2022` runner image moving from
`20261207.389.1` to `20261213.394.1`. The vcpkg package ABI for OpenBLAS changed
between those two runs, although the MSVC version (14.44.35207) did not. Which
tool on the image caused it has not been identified.

The cache key was fixed, and the cache was saved only when the key missed. GitHub
therefore reported a cache hit, vcpkg reported `Restored 0 package(s)`, and the
rebuilt packages were discarded at the end of every run.

The same logic is in `wheels.yml`, `publish-wheels.yml` and `compile.yml`.

## Acceptance Criteria

- [x] The vcpkg cache key includes the runner image version in all three workflows
- [x] Restore and save use the same computed key
- [x] A run on a new image version saves a cache
- [x] A later run on the same image restores all vcpkg packages, and the vcpkg step
      takes under a minute

## Implementation Notes

- The fallback `restore-keys` entry matches only caches with the same vcpkg version
  and package set. This leaves the stale caches behind, and stops the wheel and
  compile caches being mixed.
- A cache restored through the fallback is saved again with any new packages added,
  so it grows when an image changes the ABI. Changing `GPC_VCPKG_COMMIT` starts
  afresh.
- Caches saved by a pull request are not visible to other branches. The full benefit
  starts after the first run on `main`.
- Out of scope: installing `pybind11` outside vcpkg, release-only vcpkg builds, and
  the Intel Fortran cache.

## Related

- CIP: [CIP-0055](../../cip/cip0055.md)

## Progress Updates

### 2027-01-01 (Completed)

Merged as PR #306 and confirmed on Actions with runner image `20261213.394.1`. The
first PR runs saved caches under the new keys. Re-running the two Windows jobs
restored every package:

| Job | Packages restored | vcpkg time before | vcpkg time after |
|---|---|---|---|
| Wheels | 22 of 22 | about 26 min | 16 s |
| Compile | 6 of 6 | about 10.5 min | 15 s |

`publish-wheels.yml` has the same change but has not been run with it yet.

### 2027-01-01

Cause found from the Actions logs either side of the 2026-12-16 image change. Key
changed in all three workflows; not yet run on Actions.

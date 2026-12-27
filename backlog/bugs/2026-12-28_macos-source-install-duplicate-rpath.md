---
id: "2026-12-28_macos-source-install-duplicate-rpath"
title: "macOS: GPyc installed from source fails to import (duplicate LC_RPATH)"
status: "Proposed"
priority: "Medium"
created: "2026-12-28"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["002C"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- bug
- macos
- packaging
- python
---

# Task: macOS: GPyc installed from source fails to import (duplicate LC_RPATH)

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

On macOS 26 (arm64), a non-editable `pip install ./python` with Homebrew GCC 16, as `python/README.md` describes, builds but `import gpc` fails:

```
ImportError: dlopen(.../gpc/_gpc.cpython-312-darwin.so): duplicate LC_RPATH '@loader_path'
```

`otool -l` shows `@loader_path` twice. `python/CMakeLists.txt` sets it for scikit-build-core builds; the likely second source is Homebrew GCC, which also adds its own library directories as rpaths. Removing one copy with `install_name_tool -delete_rpath @loader_path` and re-signing makes the import work.

## Acceptance Criteria

- [ ] Cause of the second entry confirmed
- [ ] `pip install ./python` with Homebrew GCC gives an importable package on current macOS
- [ ] Wheels repaired by delocate still pass `check_native_deps.py`

## Implementation Notes

Not checked: whether published wheels, editable installs or older macOS versions are affected.

## Related

- CIP: 002C

## Progress Updates

### 2026-12-28

Found while running the gp-scuderia comparison locally.

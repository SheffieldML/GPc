---
id: "2026-12-29_repr-after-failed-constructor-segfault"
title: "repr of a model whose constructor raised crashes Python"
status: "Proposed"
priority: "Medium"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "bugs"
related_cips: ["001D"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- python
- crash
---

# Task: repr of a model whose constructor raised crashes Python

## Description

If a model constructor raises, for example for an unsupported option, the traceback still holds the partly built object. Calling `repr` on it is a segmentation fault, not an error. Anything that shows local variables does this: pytest crashed the whole run after `SparseGPRegression(..., inducing="whitenoise")` was refused. GPyc 0.1.1 is affected too.

```python
import numpy as np, gpc
try:
    gpc.SparseGPRegression(np.zeros((5, 1)), np.zeros((5, 1)), np.zeros((2, 1)), approx="nope")
except gpc.GpcError as e:
    frame = e.__traceback__.tb_next.tb_frame
    repr(frame.f_locals["self"])   # segmentation fault
```

`__repr__` calls `describe()` on a pybind11 object whose C++ part was never built.

## Acceptance Criteria

- [ ] `repr`, `str` and `_repr_html_` of a model whose constructor raised return text or raise a Python exception, for every class in `gpc.models`
- [ ] A test covers it

## Implementation Notes

Check the other model classes, not only `SparseGPRegression`: they share the pattern.

## Related

- CIP: 001D

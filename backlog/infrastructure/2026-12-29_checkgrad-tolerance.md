---
id: "2026-12-29_checkgrad-tolerance"
title: "Replace the 1e-3 checkgrad tolerance with one derived from finite-difference error"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "infrastructure"
related_cips: ["0069", "001A"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gradients
- checkgrad
- tolerance
- gpy
---

# Task: Replace the 1e-3 checkgrad tolerance with one derived from finite-difference error

## Description

GPy's `checkgrad` accepts a relative error of 1e-3, or an absolute difference below 1e-3. CIP-0069 adopts the same interface for `gpc`. That default is too loose: the #285 error reached about 5e-4 and would have passed.

Measured with GPy 1.20.0.dev0 on RBF models (dense, N=200, 3 parameters; sparse, N=1000, M=20, 23 parameters):

| Check | Dense | Sparse |
|---|---|---|
| Finite-difference error at step 1e-6, relative to the gradient norm | 1.5e-10 | 1.0e-9 |
| Same, at step 1e-5 | 9.3e-12 | 1.3e-10 |
| Gradient wrong by 5e-4 or 9e-4 passes the default | yes | yes |
| Gradient wrong by 5e-4 passes at 1e-5 | no | no |
| Correct gradient passes at 1e-5 and at 1e-6, 20 random directions each | 20/20 | 20/20 |

So the default is about six orders of magnitude looser than the error of the method on these models.

**Use a tolerance framework, not another fixed number.** `lawrennd/qig-code` CIP-0004 groups tolerances by the source of the error and gives each a derivation (`tests/tolerance_framework.py`). Its category for analytic against finite-difference results, `D_numerical`, is rtol 1e-5 and atol 1e-5. GPc took up the same idea in CIP-001A, where `D_fd` has a budget of 1e-5, but only `numerical_stability/` uses it.

## Acceptance Criteria

- [ ] The tolerance is derived from truncation and rounding error, and the derivation is written down
- [ ] Python gradient tests and `numerical_stability/` take their budgets from the same categories, with no unexplained constants
- [ ] The rule handles entries near zero: an absolute floor, or an error relative to the gradient norm
- [ ] With #285 reverted, the check fails; with it in place, the check passes on every wheel platform
- [ ] Ill-conditioned models use a documented wider budget, not a looser default
- [ ] Decision recorded on the `checkgrad` default: change it in GPy and `gpc` together, or keep 1e-3 for compatibility and use a strict check in tests

## Implementation Notes

- For a central first difference with step h, truncation error is O(h²) and rounding error is about ε|f|/h, so the budget depends on the size of the objective as well as the step.
- qig derives 1e-5 for second differences, where rounding grows as 1/h². GPc's `D_fd` note quotes the same 1/ε² argument, but gradients are first differences, so 1e-5 is a safe start and could be tightened.
- Do not apply a relative tolerance entry by entry without a floor. In the sparse model above, the worst single entry has a relative error of 6.4e-3 at step 1e-6, although the gradient is correct.
- GPy's check passes if **either** the relative or the absolute test passes, so large errors in small gradients also pass. Review this along with the number.
- Follow the qig and CIP-001A policy: never loosen a budget to hide a failure.
- GPy calls `checkgrad` more than 200 times in `GPy/testing`, and `test_tp.py` passes tolerances of 1e-2 and 2e-1. A new default there needs its own task in GPy.

## Related

- CIP: 0069, 001A
- PR: #285
- `lawrennd/qig-code`: CIP-0004, `tests/tolerance_framework.py`, `docs/source/development/testing_tolerances.rst`

---
id: "001F"
title: "Users can model dynamical outputs driven by latent forces, with first- and second-order ODE covariance functions (SIM and LFM)"
status: "Validated"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-12-03"
related_tenets: ["assert-and-verify", "compose-through-interfaces", "ecosystem-interoperability", "flexibility-with-performance"]
stakeholders: ["maintainers", "modellers", "GPy users", "GPmat users"]
tags: ["latent-force", "ode", "lfm", "sim", "multioutput", "covariance", "gpy", "gpmat"]
---

# REQ-001F: Users can model dynamical outputs driven by latent forces, with first- and second-order ODE covariance functions (SIM and LFM)

## Description

Users can model several observed outputs that are the responses of linear ODE systems to shared, unobserved driving functions (latent forces). The covariance functions are the first-order model (SIM: each output obeys \(\dot y_d = \sum_q w_{dq} u_q(t-\delta_d) - d_d y_d\)) and the second-order model (LFM: each output obeys \(\ddot y_d + C_d \dot y_d + B_d y_d = \sum_q W_{dq} u_q(t)\)). The latent forces \(u_q\) are Gaussian processes with squared-exponential covariance. The catalogue, parameterisation and observable behaviour match GPy's `EQ_ODE1` and `EQ_ODE2` kernels and GPmat's `sim` and `lfm` kernels.

**Why this matters.** GPc supports multi-output covariance through coregionalisation (REQ-0006), but that model treats outputs as exchangeable. Physical systems, such as mechanical, biological and chemical responses to shared inputs, have dynamical structure: outputs are smooth, lagged and damped versions of the same forcing. GPc cannot express that structure today. REQ-0005 and REQ-0006 both list ODE and latent force models as non-goals; this requirement lifts that exclusion for these two kernels only. GPy already has the kernels, and GPmat has the reference implementation, so GPc users would otherwise need to leave the C++ stack to use them.

**Who benefits.** Modellers of biological and mechanical systems with shared driving inputs; GPy and GPmat users porting latent force examples; maintainers who want a dynamical kernel that composes with the existing multi-output index (CIP-000D).

## Acceptance Criteria

- [x] First-order (SIM) and second-order (LFM) latent force covariance functions are available as kernels that compose with the existing multi-output index: observed outputs are indexed \(0,\dots,D-1\) and latent forces \(D,\dots,D+Q-1\)
- [x] Each kernel reproduces the model definition's covariance matrices \(K_{ff}\), \(K_{fu}\) and \(K_{uu}\) on shared fixtures within `ndlutil::MATCHTOL`, including the delay term for first-order outputs; where GPy's `EQ_ODE2` is correct (underdamped and overdamped regimes), it agrees too
- [x] The second-order kernel covers the underdamped, critically damped and overdamped regimes, and is continuous across the boundary \(C_d^2 = 4B_d\)
- [x] Every hyperparameter gradient (decay, sensitivity, delay, damping, stiffness, force scale, and latent-force lengthscale) passes a finite-difference check (`checkGradients`)
- [x] Parameters can be fixed and constrained, reachable by GPy-style paths (REQ-0008), and survive a `.model` stream round-trip; models written before this change load unchanged
- [x] The lengthscale convention for the latent forces is stated once and tested against both GPy's \(\ell\) and GPmat's inverse width \(\gamma\)
- [x] Invalid parameter values (non-positive decay, damping or stiffness where the model requires it) are rejected with a typed error, not silently clamped
- [x] Non-goals are explicit: higher-order ODEs (beyond second order); non-Gaussian or nonlinear dynamical systems; the GPy `LFM1` placeholder (deprecated and not a faithful model); time-varying coefficients; GPU backends

## Notes (Optional)

HOW is [CIP-0048](../cip/cip0048.md). The dense (FTC) path is required first; sparse approximations are in scope only where the CIP shows they are derived and checked, not assumed.

## References

- **Related Tenets**: assert-and-verify, compose-through-interfaces, ecosystem-interoperability, flexibility-with-performance
- **External Links**: GPy `GPy/kern/src/eq_ode1.py`, `GPy/kern/src/eq_ode2.py`; GPmat `kern/simKernCompute.m`, `kern/lfmKernCompute.m`, `kern/lfmComputeUpsilon.m`; Álvarez, Luengo and Lawrence (2013), "Linear latent force models using Gaussian processes", IEEE TPAMI
- Related requirements: [REQ-0005](./req0005_gpy-aligned-kernel-coverage.md) and [REQ-0006](./req0006_multioutput-covariance.md) (the non-goals this lifts), [REQ-0008](./req0008_gpy-like-parameter-access.md), [REQ-000A](./req000A_shared-model-interchange.md)

## Progress Updates

### 2026-11-29
Requirement drafted with status Proposed, alongside [CIP-0048](../cip/cip0048.md). It lifts the ODE/LFM non-goal recorded in REQ-0005 and REQ-0006.

### 2026-11-29
Phase 0 of CIP-0048 found that GPy's `EQ_ODE1` covariance is wrong for many entries (a sign error in its `lnDifErf` helper) and that GPy's `EQ_ODE2` is NaN at critical damping, and that GPy's `EQ_ODE1` has no delay term. The acceptance criteria now use the model definition as the reference. Acceptance criteria are unchanged in intent.

### 2026-12-03
Validated with CIP-0048 Closed (Phases 0–4 on main via #173). GPmat fixture comparison remains deferred.

### 2026-12-14
Nonlinear / non-Gaussian dynamical systems remain out of scope for this requirement. That exclusion is lifted for the transcriptional-regulation ODE likelihood path by [REQ-0027](./req0027_nonlinear-latent-force-ode-likelihoods.md) / [CIP-0063](../cip/cip0063.md); SIM remains the exact linear reference there.

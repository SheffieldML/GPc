---
id: "002D"
title: "Users who fit an IVM with its default settings get a usable classifier"
status: "Proposed"
priority: "High"
created: "2027-01-02"
last_updated: "2027-01-02"
related_tenets: ["flexibility-with-performance", "assert-and-verify"]
stakeholders: ["GPc users", "maintainers", "researchers comparing GP classifiers"]
tags: ["ivm", "classification", "active-set", "defaults"]
---

# REQ-002D: Users who fit an IVM with its default settings get a usable classifier

## Description

A user can create an IVM, learn its parameters and predict, without choosing any settings, and get a classifier that has learnt from the data. If it has not, they can tell.

**Why this matters.** At present the default settings can give a model that is little better than guessing, on an easy problem with every label correct. A new user would conclude that the IVM does not work.

**Who benefits.** New users of `gpc.IVM`; researchers who use the IVM as a baseline and would otherwise report a misleading result.

## Acceptance Criteria

- [ ] On published problems, a fit with the default settings is much better than guessing, with labels as given and with 10% wrong
- [ ] Two fits with the same data, settings and seed give the same model
- [ ] The number of active points is never silently lower than the user asked for and the data allow
- [ ] A user can still get the previous behaviour by asking for it, and the change is documented

## References

- **Related Tenets**: flexibility-with-performance, assert-and-verify
- **Related requirement**: [REQ-002C](./req002C_ivm-selection.md), which kept the defaults fixed

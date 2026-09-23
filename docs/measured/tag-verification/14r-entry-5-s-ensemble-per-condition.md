# § 14r. Entry 5's ensemble, per condition (2026-09-05)


`pad verify --ensemble` fits a logistic regression over the four features that
exist - `family`, `cosine`, `agree:qwen3-vl`, `freq`, plus a silence term per
instrument - out of fold and grouped by image (`verify.ensemble`, 5-fold
`GroupKFold`). Split by whether `family` can speak at all, because pooling the
two hides the only thing the fit is for:

| rows | ensemble | best single feature | delta |
|---|---|---|---|
| `family` speaks (43.8%) | **0.7802** | `family` 0.7702 | +0.010 |
| `family` silent | **0.6548** | `cosine` 0.6335 | +0.021 |

Real, and small. Worth having because it is ten lines over features that had to
exist anyway, not because stacking rescued anything: an unweighted rank-sum of
the same features scores 0.6236 against `family` alone at 0.7779 (§ 14p), so
the weights are the whole of it, and silence has to enter as its own term
rather than as a floor.

**This section is written up from the run's own report, three days late.** The
number was quoted by TODO.md entry 5 and by § 14x while § 14r did not exist -
two citations pointing at nothing, which is the failure mode this file is meant
to prevent. § 14x is the reproducible version of the same fit on a seeded draw
(0.7266 pooled), and it is the one to re-run.

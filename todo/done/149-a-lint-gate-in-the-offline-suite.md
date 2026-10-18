## 149. A lint gate in the offline suite

* **Status quo** — nothing checks for dead code. The 2026-10-17 sweep found
  by hand what `ruff --select F` lists in a second: an unused `_caption`
  factory, `_flagged`, `pipeline.EXTRA`, `RAM_GB`, two unused locals in
  `bg.py`, a shadowed import in `browse_review`, an unused import in
  `browse_views`.
* **Improvement** — ruff as a dev dependency and one test that runs
  `ruff check --select F401,F811,F841 pad tests` and fails on output. Yardstick:
  the suite stays under 30 s and the check is clean on master. `probes/` stays
  out (its F821s are `exec`-built names, false positives).
* **Code ready** — no; one test, one `pyproject` line.
* **Time** — 15 min.

**Done 2026-10-17.** `ruff` is a dev dependency and `tests/test_lint.py` runs
the three rules over `pad` and `tests`: clean, 0.05 s, and a planted unused
import fails it.

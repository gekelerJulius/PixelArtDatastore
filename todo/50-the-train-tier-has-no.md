## 50. The train set is a cut on `reject_p` nobody has certified

* **Status quo** — a generator asking for a training set gets "every live
  image past the gate": 8,516,091 of 8,925,027 live rows pass
  `pg.gate_sql()` (2026-10-09), every one with a `reject_p`, and no cut on
  it has a measured bad rate. Under it sit 166,256 rows at <= 0.0143 (v38's
  certified-clean edge), 573,433 at <= 0.05 and 1,052,251 at <= 0.10. The
  old answer, `tier = 'train'`, is on 1,586,278 gated rows and only 121,761
  of those are <= 0.0143, so the two scores do not name the same set and
  `tier` is on its way out (entry 136; it has gated nothing since
  2026-10-07).

  This entry used to be `pad suspects --train v36`, a frozen listing of the
  suspects tier. It was written and run on 2026-10-09 and dropped the same
  day: the pass re-scores a frozen round through `suspects._features`, which
  loads every row that ever had stats - 17,815,673, twice the live corpus -
  and was killed at `gpu-job.sh`'s memory cap after scoring them, with
  nothing listed. The owner's call that morning was to retire the stage, so
  the listing was not repaired. Two fixes it found are kept: `_features`'
  `emb_iso` guard read 66.0% because its denominator held retired rows
  (live coverage was 98.3%), and `_eligible` compared a datetime to an
  epoch, which is how `pad suspects --retire` died.
* **Improvement** — pick the cut on `reject_p` the way the suspects tier was
  certified (owner, 2026-09-13: <= 2% bad as a point estimate, upper bound
  <= 3%): deal a deck uniformly from the gated rows under a candidate cut,
  read the bad rate with `util.ci`, and bracket - 0.05 first, since it is a
  set the size the old tier certified (578,456). Then write the ids once to
  a file beside the reject model, because `reject_p` is rewritten when the
  model is refit and a later fit must not move the set under a training run.
  Rows scored after the file is written are listed apart: the bound is a
  statement about the population the deck was dealt from. Yardstick: the
  certified cut's bad rate with its interval, and the listed count equal to
  `count(*)` under the cut at the moment of the freeze.
* **Code ready** — no. The listing is one query over a column that exists;
  the deck is `objects.deal`-shaped and has no `reject_p` slice yet.
* **Time** — an hour plus ~300 cards per candidate cut (minutes at the
  owner's pace). No card. Worth it only once build step 1 needs a set.

**2026-10-17 (§ 14je)** - a model on 40 blind reject cards: 24/40 [0.433, 0.751], chance, so the certifying cards stay the owner's.

**2026-10-17 (§ 14jf)** - read one card at a time: 28/40 [0.53, 0.83]. Better than chance, still not the owner's line.

# 137. What text conditions a row with no `merged` caption?

* **Status quo** — `docs/generation/conditioning-text.md` cuts every prose
  length from `merged` and never from a raw captioner. `merged` is on
  616,560 live rows and ~6% of the train tier; `attrs` has 3.05M pending at
  ~34 days of card (entry 132). Other text is already stored or is a matmul
  away: the noun heads score 2,000 nouns from the stored vector for every
  row (0.825 pair AUC on the chip deck, § 14gv), `florence2` is on 5.4M
  rows, `wd-tagger` on 3.9M, `qwen3-vl` on 228k. The sprite model takes
  "tags only" or "+ subject" and no paragraph, so a noun list may already be
  all it needs. Owner, 2026-10-09: measure the noun text first; the smaller
  captioners are the fallback for `merged` otherwise.
* **Improvement** — on rows that have `merged`, build each candidate's
  subject-length text (top-k nouns over a calibrated cut; florence2's first
  sentence; wd's tags; qwen3-vl) and score it where a person wrote the
  answer: the `gt-opus` subjects (377 live rows on 2026-10-09, § 14hr; 866 when written) and knownworld, with the same
  subject
  score `bench caption` uses, per source and split at 32px. Yardstick: a
  candidate is an accepted fallback if it is equivalent to `merged` within a
  stated bound by TOST (propose ±0.03 subject, which is under a quarter of
  what the merge is worth over its inputs, +0.111 § 12b); otherwise report
  the loss with its interval and the order of fallbacks. Do not score the
  noun text through `pixel_nouns`' own text tower: both were fitted to the
  same P(yes) labels and the number would be measuring the label. The final
  word is a generator ablation and belongs to build step 3; this entry only
  decides what the loader reads until then, written as one view
  (`merged`, else the accepted fallbacks in order, with which one it was).
  If the noun text passes, `attrs`' backlog stops being a blocker for the
  sprite model and 132 becomes a question of which rows need `merged` at all.
  **First read, § 14hs** (the ruler is `bench.judged` on `--set corpus`,
  ±0.035): qwen3-vl -0.011 [-0.045, +0.023] (passes ±0.05, not ±0.03),
  z-ranked top 12 nouns -0.036 [-0.071, +0.000], neighbour copy -0.163,
  wd-tagger -0.209, florence2 -0.230. So the fallback order is nouns, then
  wd-tagger or florence2 (tied); ±0.03 needs ~1,350 labelled rows.
  **Second read, § 14ht**: with a subject head's noun in front the noun text
  is -0.044 [-0.080, -0.008] judged and +0.030 lexical (the judge is a lower
  bound on a list), so the view is `merged`, else subject + z-ranked nouns.
  **Third read, § 14hu: the `merged` in the first two was circular** (it had
  read the label). Clean, subject + z-ranked nouns are 0.696 against 0.609
  for the merge the backlog gets (+0.087 [+0.050, +0.122]) and 0.728 for one
  qwen3-vl call; the artist's words in front cost 0.058. So on the subject
  the view's order is qwen3-vl, then the noun text, then `merged` - not
  `merged` first - and the artist's words are a field beside it. Waits on the
  owner's `/ab?deck=caption` for whether `merged` keeps a place for prose.
  **Closed 2026-10-14, § 14iu:** the view is `nouns.captions(db, ids)` -
  `qwen3-vl`, else the noun text, else `merged`, with which one it was. Both
  heads are frozen in `STORE/nouns/v1.npz` and reproduce the judged text on
  the eval rows (lexical -0.003 [-0.007, +0.000]); 1,573 rows/s, the live
  corpus in 61 min, no card. It is a function and not a stored caption or a
  SQL view: a `captions` row would enter the merge prompt and re-pend
  `align`. The TOST at ±0.03 against `merged` was never the right question
  once § 14hu found the reference circular; the noun text is *over* the merge
  the backlog gets. What a scene row's paragraph is stays with the owner's
  deck in entry 139.
* **Code ready** — yes: `pad/nouns.py`, `probes/subject_head.py store` /
  `check`, `tests/test_nouns.py`.
* **Time** — spent: 7 min of idle cores for the refit. No card.

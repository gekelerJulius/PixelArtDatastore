# Where the backlog stood (2026-10-19)

Read for the state of the pipeline and the lessons the backlog had taught as of
2026-10-19. The ranking itself is [TODO.md](../TODO.md).

* **The pipeline has drained** (2026-10-20): every stage is at 0 pending,
  `artist-focus`'s 1.42M included, and arrivals (~180/h) clear in minutes.
  What the predicates still hold back on purpose is `caption-qwen3-vl` on the
  4.31M gated non-scene rows, whose subject text is the noun head's (0.696
  against qwen3-vl's 0.728, § 14hu, unmeasured on sprites). The generator
  entries lead now.

* **The end of the pipeline is three stages, not seven** (2026-10-17). Most
  of the GPU backlog wrote text nothing read (§ 14iy): `attrs` (1.89M rows,
  10-21 days), `neighbours` and florence2 left on 2026-10-16 (done/141, 142),
  and the tagger on 2026-10-17 for `noun-tags`, which writes `content_tags`
  off the stored vector (done/143, § 14jd). What is left past the gate is
  `caption-qwen3-vl` (Qwen3-VL-4B on scene rows, § 14ja), `align` and
  `artist-focus`.
* **The gate had a hole the size of half the corpus** (§ 14hf). 3,783,316
  live rows - the largest tier - passed as `unscored`, because `_iso` dropped
  every arrival newer than its cached matrix. They were 84% of `attrs`'
  backlog, and the scored rows on the same source are 85% reject. Fixed and
  re-tiered the same day (done/120, 117 min): unscored 2,316, `attrs`' gated
  backlog 2.63M -> **638,886** (~14 days -> ~3.4). `embed-text` (retired, done/121) and the
  captioners' chunking (122, applied) are the same lane's smaller two.
* **Labels are minutes, not weeks** (§ 14hg): a card is 0.7-2.7s, and every
  owner-blocked entry together owes ~6,500 cards, ~3 hours. What binds is
  how many each deck asks for (`/label` deals style, same-hand and pair
  cards since done/123), and the half of a deck the store
  already proves needs no card (though not 39's: § 14io). Read a "Time" line in cards at
  ~1.5 s/card.
* **The corpus is 5,749,197 live** (17,443,351 rejected): pixilart 4.10M,
  spriters 1.04M. It was 8,925,027 on 2026-10-09; the reject gate has retired
  6.43M rows since 10-05, the per-source cuts on v5 among them (§ 14ie,
  § 14if). 263,044 live rows have a merged caption.
* **`tier` gates nothing and nothing writes it.** `pg.gate_sql()` stopped
  reading it on 2026-10-07 and `suspects` left `STAGES` on 10-09 (§ 14hp), so
  860,447 live rows have none. A train set is a cut on `reject_p` that nobody
  has certified (entry 50). The stage is gone from `pg.PENDING` too, with
  its index, its tier writers and its round loop (done/136, § 14ii).

The notes from 2026-09-27 below still hold except where the lines above
replace their numbers.

* **Every head is limited by its labels, not its vector** (§ 14ey: the
  seventh representation change inside ±.002). So the labelling itself is now
  the top of the list. The scheduler (99, done) serves the SEEN four first,
  because they are the heads still climbing (§ 14ez); reject, pixel art, kind
  and pref are flat. Blind re-asks turn label noise into a number (100). The owner
  treats the old medium answers as noisy; they are re-asked first.
* **The generator's conditioning is content, style, palette, medium,
  perspective and mood, each as a clean part of the embedding.** Content
  (101, 102; a linear span or a nonlinear head of the image is ruled out, § 14fd, § 14fe) and style
  (103) build on the axis catalogue (§ 14ff: colour, medium, dither, aa,
  perspective and bg are stored bases; the flip is not an axis);
  VISReg's corpus-wide store (98) waits on 103's style eval.
* **The corpus was 5,032,125 live (2026-09-27).** Three rules have retired most of what
  arrived: the medium gate at 0.5 (1,786,603, § 14ej), the v4 reject gate
  over the whole corpus (3,251,999, entry 96) and head77's top 20% (374,875
  with families, § 14en), besides 683,307 proved duplicates. Pixilart is
  3.02M of the live rows and spriters 1.42M.
* **What was retired is read far less than what was kept.** v4's retirements
  are now read (990 cards, § 14fl): v4 could not rank its own mistakes, and
  v5 replaced it on 2026-09-29. The medium gate runs daily since 2026-10-22
  at 0.46% loss against 5%; its denominator still predates `borderline`, which
  is a tenfold margin away from mattering (todo/done/76).
* **The captioners are told things now** - the layout of a montage (§ 14ew)
  and the kind head's medium (§ 14ex) - so the kind head's weak kinds are
  written into captions. Entry 13's kind strata do not fix that: their
  labels buy nothing a kind label from elsewhere does not (§ 14iv).
* **The generator is next** (2026-10-19): every stage but `artist-focus` is at 0
  pending, so 153 (the sets) and 92 (the bench) head the list, and 50, 86,
  93 and 155 are their parts. Phase 1 is dropped (done/154). klein trains at
  8x (done/158, § 14jn); 156 and 157 are the models, and 157 is built only if it
  beats 156's sprite arm.
* **The instruments** (5, 14, 17, 30, 39) are labelling budgets with no
  consumer asking; they sit low until one does.

**The method lessons, one line each** (each cost a wrong conclusion or a
booked pass):

* Split by source or class before quoting a difference (§ 14af, § 14ah, § 14ai).
* Ask a kill-gate of a few hundred rows before booking the pass (§ 14u, § 14ah).
* Read the card while the stage runs (§ 14f, § 14g).
* A single-process bench of a CPU stage is a floor, 1.4x low twice (§ 14am).
* A phase that prints nothing is a phase nobody measures (§ 13c, § 10b, § 10c).
* A hand-labelled queue is its own residue, not a clean population (§ 14bk, § 14bl).
* A bar without its bound is decoration, and a perfect run is where a point
  estimate misleads most (§ 14bh).
* Re-derive a pre-registered bar when the population under it changed: 23
  pairs became 54 and "clears chance" became "clears the majority" (§ 14cg).
* A filter on a column an audit wrote is only as complete as the audit; where
  a proof is cheap, filter on the proof (§ 14ci).
* A pending set over the columns a stage *writes* is only resumable while its
  *inputs* are immutable: the re-embed left `stats.notpix` wrong on 28.5% of
  rows and unable to re-pend (§ 14de).
* Read the row before pricing a probabilistic join. The snapshot had held the
  path since the day it was written, and a 70.5% fingerprint was specified,
  measured and nearly booked around a field nobody re-read (§ 14cp).

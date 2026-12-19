# 139. Captions and tags from the stored SigLIP2 vector, not from a captioner per image

part 1 of [139. Captions and tags from the stored SigLIP2 vector, not from a captioner per
image](../139-captions-from-the-stored-vector.md) · next: [The way forward, in order (proposed
2026-10-09)](02-the-way-forward-in-order-proposed-2026-10-09.md)

* **Status quo** — every image is encoded three more times after
  `embed-image` (florence2's DaViT, wd-tagger's EVA02, qwen3-vl's tower) and
  then merged by an LLM: `caption-florence2` 3.21M pending at 11.4 img/s
  (~78 h), `caption-wd-tagger` 4.59M at 57.4 (~22 h), `attrs` 3.09M at 62-127
  calls/min (~34 days). **The merge is the bill, not the captioners.**
  `merged` is on 616,560 live rows. The vector already names nouns better
  than any captioner (head 0.825 pair AUC on the chip deck against wd 0.726,
  florence2 0.69, `merged`'s own nouns 0.653, § 14gv; +0.016 [-0.011, +0.044]
  behind qwen3-vl's yes/no, § 14gg), and its z-ranked top 12 nouns name the
  hand-written subject nearly as often as `merged` (0.703 vs 0.741, -0.036
  [-0.071, +0.000] on 955 corpus-drawn rows, § 14hs) - but in no order: the
  top noun is the subject on 43% of rows, 22% unstandardised. **That 0.741
  was a merge that had read the label (§ 14hu): clean, the merge the backlog
  gets is 0.609, qwen3-vl alone 0.728, and subject + z nouns 0.696.** A subject head
  fitted on `merged`'s first noun reads the subject in one word as often as
  that noun does (0.551 against 0.546, § 14ht), and 28.5% of the gated `attrs`
  backlog is scene rows, the only ones that read prose: ~0.90M of 3.15M.
  **Since 2026-10-10 those rows get one qwen3-vl call first** (`caption-qwen3-vl`,
  1.51M pending with the rows `attrs` had done, 193 img/min, 5.4 days, § 14hv).
* **Improvement** — a row's conditioning text comes from its stored vector
  plus exactly computed pixel facts, with a VLM only as a teacher on a
  sample. Yardstick, per option below: `bench.judged` on `--set corpus` against
  `merged` (§ 14hs: judged subject, its shuffled floor, the lexical hit and a
  paired interval of ±0.035 on 991 rows; `probes/vector_text.py corpus`
  prints it for texts that are not stored; on a list the judged rate is a
  lower bound and the lexical hit an upper one, § 14ht), and the nouns it writes on the chip deck, which must not fall
  under
  the head's 0.825. A text that passes replaces `attrs` for the rows it
  covers; what that is worth is 34 days of card.
* **Code ready** — partial: `probes/vector_text.py` (noun text, neighbour
  caption), `probes/subject_head.py` (the subject head, its label gate and
  the subject-plus-nouns text), `bench.judged` and the 1,000 `gt-corpus` subjects (the ruler),
  `probes/strata_caption.py`, the heads in
  `scratchpad/content_distill.npz`. `probes/prefix_caption.py` (the prefix captioner and its text-only control, § 14ix).
  No view; the subject head and the decoder are probes, not stages.
  The scene rows' prose is a running stage (`caption-qwen3-vl`).
* **Time** — the owner's caption cards are in `/label` (300 rows,
  minutes); option 2's full-set run is done (2.58 h of card, § 14iz; its 50k
  gate took 1h40, § 14ix).

Entry 137 is this entry's first rung (what the loader reads today); 134 is
its prefix half. Both stay where they are.

### After the ablation (2026-10-09, § 14hu) - read this first

**The `merged` reference below was circular.** `build_prompt` fed the
hand-written label into the merge; 957 of the 994 stored `merged` captions on
`--set corpus` were written after it. Every "against `merged`" figure in this
entry from § 14hr-14ht is withdrawn; fixed in `build_prompt`. Re-merged clean
on the same rows (`probes/merge_ablate.py`):

| text | judged subject | against qwen3-vl alone |
|---|---|---|
| qwen3-vl alone | 0.728 | |
| subject head + z-ranked nouns (matmul) | 0.696 | -0.032 [-0.066, +0.003] |
| merge, all sources | 0.693 | -0.035 [-0.057, -0.013] |
| merge without qwen3-vl (what the backlog gets) | 0.609 | -0.119 [-0.153, -0.082] |

The noun text is **+0.087 [+0.050, +0.122] over the merge `attrs` writes
today**. So on the subject `attrs`' 34 days buy less than the store already
holds, and one qwen3-vl call beats every merge.

Done this pass: `attrs` and `artist-focus` work scene rows first
(`images.scene_p`, revision 0017; entry 132's second key); `/ab` serves a
second deck. Open, in order:

1. **Owner: the caption cards, at the top of `/label`** (300 rows on 150
   gated scene images; 22 in: qwen3-vl over today's merge 6 of 9, over the
   merge given it 8 of 8, § 14hv). It now decides one thing: whether `attrs`
   still runs on a scene row after qwen3-vl has. `probes/merge_ablate.py
   picks` reads it. If `attrs` stays on scene rows, its order becomes scene
   rows as a bucket, then `reject_p`: 0.9 days against 5.2 to 90% of the
   pending train-tier scene rows (§ 14ip, done/132), one index with it.
   **Read 2026-10-14 (§ 14iy), 84 cards:**
   * qwen3-vl alone against the merge given it plus the artist's words:
     20 of 28 decided, 0.71 [0.51, 0.87];
   * qwen3-vl against today's merge: 40 of 72, 0.56 [0.43, 0.67].

   So a merge on a scene row after qwen3-vl is not wanted. Nothing reads
   `merged` on a sprite row either, so the cut is entry 141 (the whole
   stage). The owner calls it.
2. Done 2026-10-14, § 14iu (done/137): the noun text is
   `nouns.captions(db, ids)`, computed from the stored vector at read time
   (1,573 rows/s) with both heads frozen in `STORE/nouns/v1.npz`. Not a
   stored caption: that row would enter the merge prompt and re-pend `align`.
3. Done, § 14hw: `scene` is a stage on a frozen head, so new rows get
   `scene_p` on their own.
4. Done 2026-10-14, § 14iw: step 3 of "the way forward" below. Relation
   words are in the vector beyond the caption's own nouns (`merged`: verbs
   +0.051 [+0.046, +0.054] AUC, prepositions +0.031, counts +0.140, where a
   noun is +0.062; qwen3-vl +0.095 / +0.097 / +0.232 against +0.147), and
   left against right is the weak one at 0.666 [0.627, 0.707]. The label is
   the captioner's word, not a graded relation. So step 5 is open and needs
   nobody: **option 2's 50k-pair gate, ~half a day of work and ~1h of card**
   (`probes/relation_words.py`). Count words (0.91-0.92 from the vector
   alone) are a tag head for the cost of a fit.
5. Done 2026-10-14, § 14ix: option 2's 50k gate passes for the `qwen3-vl`
   teacher (`probes/prefix_caption.py`, 1h40 of card). Qwen3-0.6B + LoRA on
   8 soft tokens of the vector beside the noun text writes relation words
   the same decoder without the vector cannot: verbs +0.056 [+0.044, +0.068]
   micro-F1 against the teacher's caption, prepositions +0.046, counts
   +0.278, all over the neighbour copy. On the subject it is level with the
   noun text (-0.007 [-0.051, +0.033]), +0.046 [+0.007, +0.084] over its
   text arm and -0.042 [-0.081, +0.000] behind qwen3-vl, at 39 img/s with
   the card at 97% (12x `caption-qwen3-vl`; today's 535k scene backlog in
   3.8 h). `merged` is the worse teacher: its student loses the subject to
   the noun text by 0.071. A caption names nouns far under the head (chip
   deck 0.546 against 0.825), so it goes beside the noun text, not in place
   of it. **The ruler shrank**: `reject_gate:v5` retired 452 of the 1,000
   `gt-corpus` rows on 2026-10-13, so `--set corpus` is 546-547 rows and
   about ±0.042.
6. Done 2026-10-14, § 14iz: the full-set run **fails the subject half of its
   bar**. On 905,072 pairs, one epoch, 2.58 h of card:
   * held loss 0.937 → 0.745;
   * relation F1 at or above the 50k gate's: counts +0.069
     [+0.020, +0.114], nouns +0.030, verbs and prepositions flat;
   * the subject against `qwen3-vl` is -0.037 [-0.077, +0.004], against a
     ±0.042 bar.

   Every text off the pooled vector sits at 0.734-0.742 (the noun text, both
   students) against the teacher's 0.777. So the gap is the input, not the
   data. Rate: 42.0 img/s at 97%, so the scene backlog would take 3.5 h
   against 46 h.
7. **Closed 2026-10-16, not booked (§ 14iz).** On the owner's cards
   qwen3-vl won 49, the student 24, with 8 ties: 0.33 [0.22, 0.45] of the
   decided. The bar needed 45 of the 68 cards left, so the deck was closed
   (priority 0). The student misses small details. As planned before the
   cards: Writing the scene backlog with the student costs ~0.037 of
   the subject for 42 h of card, and adds counts and relations.
   * **Ruler** (149 owner cards, minutes): the student's paragraph against
     stored `qwen3-vl` on the corpus ruler's gated scene rows, dealt
     2026-10-14 as `ab:student` at the top of `/label` (210)
     (`probes/prefix_caption.py deck --full`; read with `picks`). Booking the
     swap needs the student's share of the decided at least 0.4 at its lower
     bound. When dealt out, drop its priority to 0.
   * **Closing the gap needs a different input,** not more pairs: the image
     tower's patch tokens in place of the pooled vector. That is a new
     probe with a re-encode of every row (~3.8 h of card per pass,
     § 14v), not a decoder change.
8. **A cheaper teacher that reads the pixels (2026-10-15, § 14ja).**
   Qwen3-VL-4B Q8 is level with the 8B on the subject, +0.004 [-0.031,
   +0.040] on the ±0.042 bar, at 1.49x the rate, so the scene backlog would
   take ~31 h against 46 h. The 2B (2.0x, -0.070) fails, and the 8B at
   Q4_K_M is no faster (0.97x).
   **The owner's cards pass it (2026-10-16):** the 4B won 25, stored
   qwen3-vl 18, with 1 tie, 0.58 [0.42, 0.73] of the decided, on the bar
   "not measurably worse". The deck was closed at 43 decided, because no
   card left could have failed it (priority 0).
   **The vision soak** runs the stage's own next 20,000 rows through a
   llama-swap entry of its own, `qwen3-vl-4b` (added 2026-10-16, beside
   `qwen3-vl`; `probes/cheap_teacher.py soak`). Nothing is written to the
   store. **It held:** 20,000 rows in 62.8 min at 318.5 img/min (card 89%,
   181 W, 7.1 GB peak), 0 failed requests (upper bound 0.00018), 0 empty
   texts, and nothing in `llama-server.log` or llama-swap's journal. That is
   1.32x the 8B's 240.4 standalone, which puts the 479,688 pending
   `caption-qwen3-vl` rows at ~25 h against ~33 h. The texts are kept in
   `scratchpad/cheap_teacher/soak-4b.json` (untracked).
   **Decided and done 2026-10-16 (the owner: "retire what we can retire
   and switch completely to 4B"):** option (b) with (c)'s retirements. The
   shared `qwen3-vl` llama-swap entry serves the 4B (alias `qwen3-vl-4b`);
   the 8B stays as `qwen3-vl-8b`, the judge `bench.JUDGE_MODEL` asks so that
   judged numbers stay on one ruler, and the way back. `attrs`, `neighbours`
   and florence2 left `STAGES` (141, 142); `artist-focus` stays and runs on
   the 4B after its text bench (144, § 14ja). The stage keeps writing
   `model = 'qwen3-vl'`, so no reader changes: a caption written after
   **2026-10-16 18:10 UTC** is the 4B's, and `captions.created_at`
   says which. `pipeline.LLM_MB` is 7200, the soak's 7,107 MiB peak.
   Leftovers: 145 (patch tokens), 146 (distil the 2B), 147 (speculative
   decoding).

Done 2026-10-10 (§ 14hv): the 1,214 live label-contaminated `merged` rows
are re-merged; `caption-qwen3-vl` is a stage, scene rows only, first in the
GPU lane, 193 img/min at 92%, 1.51M pending = 5.4 days (revision 0018).

### The big picture after the ruler (2026-10-09, § 14hs and § 14ht) - superseded above where it cites `merged`

What the measurements say:

1. **The subject comes from one VLM look, not from the merge.** qwen3-vl
   alone is -0.011 [-0.045, +0.023] against `merged`; florence2 and wd-tagger
   are 0.21-0.23 under it, so the merge is not getting its subject from them.
2. **Most of it is in the stored vector.** The z-ranked nouns are 0.04-0.05
   under `merged` judged (a lower bound for a list) and level or ahead
   lexically; a subject head puts a subject word first for a matmul.
3. **One word is a different game from twelve.** No reduction of `merged` to
   a subject passes 0.60, and the head is at 0.551. The generator's "+
   subject" slot is `merged`'s first *sentence*, so whether a word plus nouns
   serves it as well is build step 3's ablation, not a caption bench.
4. **`merged` misses the subject on a quarter of rows**, and every student of
   it inherits that.
5. **The ruler reads the subject only.** What `attrs`' 34 days buy beyond it
   (relations, counts, facing) is unmeasured.
6. **Under a third of the backlog is owed prose.** Scene rows are 28.5% of
   the gated `attrs` backlog.

Options, and what was done with each:

| | Option | State |
|---|---|---|
| A | Subject head on the stored vector | **done, § 14ht**: equals its teacher at 0.551; the 0.741 bar was mis-set and is withdrawn |
| B | Text LLM picks the subject from the top 12 | **ruled out**: 0.460, 0.09 under A |
| C | Work `attrs` for the rows that read prose | counted (~0.90M of 3.15M); the order itself is entry 132, which now has a second key |
| D | qwen3-vl alone in place of the merge, for prose rows | open: equivalent on the subject within ±0.046; the rest is the owner's A/B deck. § 14bv's -0.123 for one call was a lexical score and wants a re-read under the judge |
| E | Prefix captioner on the vector | **50k gate passed, § 14ix**; **full set fails the subject TOST, § 14iz**: -0.037 [-0.077, +0.004] against qwen3-vl, level with the noun text, counts +0.069 over 50k, 13x the teacher's rate; the swap is the owner's call on the whole-caption cards |

Path from here, best first:

1. **Write the loader's view** (137): `merged`, else the head's subject plus
   the z-ranked nouns over their cuts, with which one it was. The sprite model
   stops waiting on `attrs`.
2. **Order `attrs` scene rows first** (132), so the card goes to the rows
   that read a paragraph: ~10 days for all of them.
3. **Owner's deck for D**: `merged` against qwen3-vl on the 1,000 corpus rows
   (both stored), with the Strata A/B beside it. If qwen3-vl holds, prose is
   one call at ~200 img/min and the ~0.90M rows are ~3 days.
4. **A relations ruler** (labels for "who is doing what to what" on the same
   1,000 rows), only if 2-3 leave a prose backlog worth replacing; it is what
   step 3 below and option 2 are both blind without.

### What a caption has that the vector's nouns do not

1. **Salience** - which of the nouns is the subject. Measured, § 14hr; a text
   problem, the list holds the answer.
2. **A list rather than scores** - no rank is a cut (ranks 1k-10k are still
   47% yes, § 14gm); a per-noun cut needs asks.
3. **Relations, pose, facing, counts, lettering.** The flip is not an axis of
   the pooled vector (§ 14ff), so "facing left" cannot come from it by any
   method. Counts and layout are partly in `objects`' islands (118) and the
   sheet grid, which are stored.
4. **Content nobody named** - head and captioners fail together there (odds
   ratio 4.5, § 14gq); no vector-only method fixes it and neither does a
   better student.

Not in the gap: colour, size, palette, scale, dither, background, grid,
frames. They are computed from pixels, more exactly than a VLM writes them
(§ 14gx rewrites colour words from the colour map).

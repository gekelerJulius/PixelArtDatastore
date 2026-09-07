# Propose-then-verify: the design, and which half of it survived

The caption stages were designed around one idea: **a candidate needs positive
visual evidence to enter the result, and failure to disprove it is not
evidence.** That rule still governs everything below `caption` in
[pipeline.md](pipeline.md), and it is the reason `align` exists as a separate
stage from the captioners.

The rest of the original design was an outside model's advice, written before
any of this was measured. Most of it has since been *tested* on this corpus,
and this file is now mainly a record of which parts became the pipeline and
which parts are dead. The full transcript it was written from is in git at
`8911501` (2026-09-02); nothing has been quietly reinterpreted, it is just no
longer the shortest way to read the argument.

## What became the pipeline

**Ask several cheap opinions, then score each against the image.** Not one
model retried, but four independent ones - `florence2`, `wd-tagger`,
`joycaption`, `qwen3-vl` - plus the artist's own words through
`artist-focus`. `align` scores every source separately against the image in
SigLIP2 space, so "which of these describes the picture" is a rank rather than
a belief (pipeline.md § 9).

**A gate, and an abstention behind it.** `align.GATE` (0.109) is the threshold
a source must clear; an image where *every* source is below it goes to
`neighbours`, which asks what the artists of the nearest images called theirs,
and requires a `QUORUM` before it will write anything. An image with no
determinable subject gets no subject. That is the "abstain" step of the
original loop, and it is the only part of the loop that survived.

**The author's text raises recall and never overrides the image.** `focus`
distils the artist's post down to the part that is about the picture, and it
enters `attrs` as one source among several - outranking the models, but still
scored by `align` like anything else (§ 2f: "the artist is right" is false on
average, and `align` knows which ones).

## What was measured and is dead

Each of these was in the original design and each cost a measurement to
retire. The numbers are in [measured.md](measured.md); the one-line versions:

| Proposed | What happened |
|---|---|
| Retry loops with an exclusion list; 2-3 rounds then abstain | Ruled out. Multi-hypothesis re-rolls (beams, sampling, other task tokens) buy nothing over the fixed order (§ 1, § 2) |
| Candidate lists instead of captions, from a small VLM | One LLM pass emitting the whole schema is 11.2 img/min against 42-97 for a caption, and no better on subject (TODO entry 0) |
| Localization (Florence-2 grounding, later SAM3) to confirm a candidate | **Killed by § 14n.** Mask area scores AUC 0.557 - the localisation carries nothing. What works is one scene-level presence scalar, i.e. the same class of instrument as the cosine, which is already the gate |
| Per-tag calibrated thresholds, 98-99% precision | Not reachable from any single instrument (§ 14p), and the verdict set is 184 tags over **25 images** (§ 14o) - enough to fit three or four features, not per-tag calibration. `/label?q=tags` is the queue that changes that (§ 14ao) |
| Absence prompts and margins over competing labels | `notpix` is the one place this shape survives, as an open-set prompt list, and it is a *ranking* rather than a verdict (§ 4e) |
| SmolVLM-500M as the proposer | Never adopted; `qwen3-vl` at 8B won the blind test on both axes (§ 2, § 14g) |

## What replaced the verification half

The original doc assumed one verifier could be made precise enough to accept or
reject a tag. It cannot: on wd-tagger's own tags every instrument measured so
far is under 0.78 AUC, and the whole-image cosine - the incumbent, and the
cheapest thing here - is 0.6170 (§ 14p). So the current design is an **ensemble
of cheap independent features** rather than a hunt for one good verifier:
family consistency, the cosine, cross-instrument agreement, and tag frequency,
fitted out-of-fold (§ 14r, § 14x). TODO entry 5 owns that, and `pad verify`
ranks any candidate feature against a negative control with no human labels at
all.

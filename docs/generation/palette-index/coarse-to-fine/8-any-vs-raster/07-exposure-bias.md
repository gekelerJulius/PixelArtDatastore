# Not the data, not the plan: exposure bias (2026-11-17)

previous: [The 64 px stage](06-the-64-px-stage.md) · [index](../8-any-vs-raster.md) · next: [What the pixel head
sees](08-the-head-s-view.md)

## More data moved the loss and not the draws (queue81)

The pixel model had stalled at about 35 epochs of 94k scenes, so queue81 resumed it on s64b
([s64b_data.py](../../../../../scratchpad/s64b_data.py), untracked): every gated whole image of at most 64 px, sprites
too, plus 2.0M bigger images as 64 px crops whose nouns come from the crop. Held-out CE fell from 0.5075 to 0.4958.
At its 805 train-min full eval the draws were where they had been:

| Arm | struct_auc | stat_gap | dino_fd32 | clip_fd32 | clip_probe | dino_probe |
|---|---|---|---|---|---|---|
| prior plans | 0.684 | 0.221 | 11.85 | 4.39 | 0.967 | 0.991 |
| real plans | 0.669 | 0.145 | 11.74 | 3.98 | | |
| 497 min, before the data | 0.651 | | 11.57 | 4.54 | | |

Re-planning the undrawn rows from the drawn ones every 4 block rows (REPLAN) lost each time: struct 0.797, and 0.828
after a fix, against about 0.75 for the drawn plan. It is dropped.

## The draws flatten down the raster

A DINOv3 linear probe (folds grouped by scene, real against real about 0.50) on halves of the draws:

| Draws | n | whole | top half | bottom half |
|---|---|---|---|---|
| prior plans | 192 | 0.982 | 0.920 | 0.961 |
| real plans | 32 | 0.935 | 0.879 | 0.882 |

Colour changes per pixel along a row, by quarter of the scene's height:

| | q1 | q2 | q3 | q4 |
|---|---|---|---|---|
| reals | 0.192 | 0.256 | 0.323 | 0.271 |
| prior-plan draws | 0.168 | 0.257 | 0.272 | 0.198 |
| real-plan draws | 0.167 | 0.245 | 0.277 | 0.202 |

The bottom half loses 16-27% of its changes, with real plans as much as with drawn ones.

## Teacher forced, the bottom is the easy part

queue82 split held-out CE by position, on edge pixels (where the colour changes):

| Where | CE on edge pixels |
|---|---|
| image top quarter | 1.211 |
| image bottom quarter | 1.079 |
| image border (7% of pixels) | 1.475 |
| image inside | 1.117 |
| block top/left row and column | 1.128 |
| block bottom/right (not top/left) | 1.179 |
| block centre | 1.083 |

Given the real rows above, the model predicts the bottom better than the top. Free running, the bottom is where it
loses detail. So the gap is exposure bias: the model reads its own slightly flat rows and continues them flatter. A
block's bottom/right pixels cost 5-9% more than its centre, a small effect, and the border is hard but rare.
[learnings rule 25](../../../learnings.md).

## queue82: a look-ahead plan head

queue82 resumed queue81 with LOOKW 0.1: each block also predicts the real plan 1-8 block rows below it. Its first
mini (about 919 train-min) read struct 0.752, lone1 0.030 (reals 0.054, flatter than before) and dino_fd32 11.17.
Its second (about 950 train-min) read stat_gap 0.390, lone1 0.041,
dino_fd32 10.15, struct 0.749 and the probes 0.965/0.981, with held-out CE up 0.004 (0.5011 to 0.5055). It does not
hurt, so queue83 resumed from it with the head kept.

## queue83: train on its own samples

`SELF=0.5`: in each window a U(0, 0.5) share of the blocks is read as the model's own sample (T 1, from a no-grad
teacher-forced pass over just those blocks), with block tokens summarised from it, and the targets stay real. This
is parallel scheduled sampling. It is the cheapest form of training on what the sampler sees (rule 13), and a
two-pass parallel draw costs one extra forward pass, not a raster loop. Prior work on the same failure: xAR's noisy
context ([2502.20388](https://arxiv.org/pdf/2502.20388v1)), self-autoregressive refinement
([2512.06421](https://arxiv.org/html/2512.06421v1)) and BIGFix ([2510.12231](https://arxiv.org/html/2510.12231v1)).

Every eval also draws a prefix arm: the same held-out windows drawn whole and with the real top half given, both on
the real plan, saved as token maps; [prefix_rows.py](../../../../../probes/palette/prefix_rows.py) reads their
changes per quarter.

Expected: the bottom quarters' changes move toward the reals' and dino_probe falls below 0.97 within 2-4 h, while
held-out CE rises a little (it reads part of its input wrong). If CE rises and the draws do not move, SELF's share is
too small or the one-pass sample is too unlike a raster draw: try 0.8, then a two-pass sample. If the draws turn
noisy (lone1 above the reals'), lower it to 0.25.

## Ideas kept for later (ranked 2026-11-17)

The brainstorm behind queue83, ranked by how likely each is to close the critics' gap, then by speed and
simplicity. Take the next one down if SELF does not move the bottom quarters, and re-rank on what it shows.

1. **Train on its own samples** (queue83, SELF). If one teacher-forced pass is too unlike a raster draw, the next
   step is a two-pass sample (pass 2 reads pass 1's swapped blocks), then sampling a few raster rows for real.
2. **Real-prefix eval arm** (in queue83). A diagnostic, not a fix: it says whether the bottom half is lost to the
   top half's drift (prefix draws match the reals) or is hard on its own (they do not).
3. **A refine pass after the raster draw.** A bidirectional editor (the same trunk without the causal mask, or a
   small MaskGIT over pixels) re-draws a random share of blocks given everything around them, in a few rounds.
   Pick the blocks at random: confidence picks shift the distribution (Generative Refinement Networks). Prior work:
   SAR ([2512.06421](https://arxiv.org/html/2512.06421v1)), BIGFix ([2510.12231](https://arxiv.org/html/2510.12231v1)),
   TensorAR ([2505.16324](https://arxiv.org/html/2505.16324v2)). Cheap check: re-mask 20% of a real scene's blocks,
   refill with the current causal model given the real rows around them, and see if the DINO probe can tell.
4. **The look-ahead plan head** (queue82, LOOKW). Kept in queue83: its second mini read better on stat_gap, lone1
   and dino FD, tied on struct and the probes.
5. **Stronger or future DINO alignment.** REPA from the trunk to the DINO patches of rows not yet drawn, at a third
   of the depth (iFSQ found layer 8 / one third best, [2601.17124](https://arxiv.org/pdf/2601.17124.pdf); GigaTok
   [2504.08736](https://arxiv.org/html/2504.08736v2) and ARRA [2503.07334](https://arxiv.org/html/2503.07334v4)
   align AR states to a foundation model). Confirm any gain with CLIP, since the bench reads DINO (rule 18).
6. **Best of N at draw time with a critic outside the judges' features.** Rule 17 says a verdict works where a
   gradient does not (best of 16 gave SigLIP -0.045). It costs N draws, so it is weighed against the time budget.
7. **A temperature ramp down the image** (an eval arm only). If the bottom flattens, a slightly hotter T there may
   offset it. It treats a symptom, so it is a stopgap and a test of the diagnosis, not a fix.

Added 2026-11-17, if SELF moves the draws too little (read the prefix arm first: prefix draws that match the reals
point here, flat prefix draws point to 3 and 6):

- **A contiguous suffix, not scattered blocks.** In a draw everything above is the model's own; SELF's swapped blocks
  keep real neighbours, an easier case. Swap all blocks from a random row on. The cheapest change; try it first.
- **Hotter or older guesses** (T above 1, or an older checkpoint), so training covers the worst drift, not the mild.
- **Professor forcing** ([Lamb 2016, 1610.09038](https://arxiv.org/abs/1610.09038)): a small critic on the trunk's
  hidden states, read on real and own context, pushes the two to match. It targets the drift itself and stays out
  of the judges' features (rule 18). Live critics have frozen before (rule 19).
- **Lean on the plan.** Corrupt the read context harder than the plan, so the model trusts the anchor that does not
  drift.

Added 2026-11-18 (owner), after the head's wider view (A) is read, and only if it helps while dense scenes stay flat:

- **Raster within regions, the regions spread apart, then a pass that reads all four sides.** The checkerboard's gain
  (both-sides context) at region size, without its speckle, since neighbouring pixels stay sequential (PAR,
  [2412.15119](https://arxiv.org/html/2412.15119v1)). Other orders tie raster at best: ANY lost on FD32 and struct at
  every T ([03](03-t-0-9-closes-the-curve-and-l4-conditions-on-the-crop-s-nouns-20-30.md)), RandAR and RAR tie it or
  keep it to draw, and checkerboard first passes cost about 4% likelihood in compression. About a day of code.

queue83's first mini (30 min of SELF): lone1 0.049, lone4 0.083 (reals 0.054, 0.092), CE 0.5070, but dino_fd32
16.3 and the probes 0.986/0.993. The owner read the sheet as better: more recognisable shapes and regions, fewer
random blobs. The detail I saw was partly ragged. Judge on the next minis' trend, not this one.

queue83's full eval (2 h of SELF, 128 windows) fixed the flattening and lost on every critic:

| Arm | struct_auc | stat_gap | lone1 (reals 0.055) | dino_fd32 | clip_fd32 | clip_probe | dino_probe |
|---|---|---|---|---|---|---|---|
| queue81, prior plans | 0.684 | 0.221 | | 11.85 | 4.39 | 0.967 | 0.991 |
| queue83, prior plans | 0.778 | 0.188 | 0.063 | 14.50 | 5.19 | 0.983 | 0.998 |
| queue83, real plans | 0.772 | 0.184 | 0.064 | 12.88 | 4.46 | 0.978 | 0.997 |

Row changes per quarter, 128 windows: reals 0.232 0.272 0.287 0.240, whole draws 0.240 0.271 0.290 0.238, real
top half given 0.232 0.272 0.278 0.231. The cause is in the guess: the teacher-forced head drew each pixel from the
real pixels before it in its block, so a swapped block was the real one with per-pixel noise. That is speckle, not a
drawn block (rule 11), and the model learned to read and write it. queue84 restarts from queue82's end with the
guess drawn pixel by pixel within each block, as the sampler draws, and nothing else changed.

## queue84: a drawn guess was worse

queue84's first mini, with the guess drawn pixel by pixel: lone1 0.099 (reals 0.054), struct 0.861, dino_fd32 22.1,
clip_fd32 7.26, both probes 0.995, held-out CE 0.5111 (queue82 0.5055). Whole draws changed colour more than the
reals in every quarter (0.261 0.310 0.350 0.288 against 0.186 0.230 0.254 0.200). It was stopped and queue82's recipe
resumed (queue86). Reading: with real targets behind the model's own context, the target often disagrees with what
the context shows, so the model learns to trust its context less, and its distribution widens into noise. A speckled
guess is easy to spot and discount, a drawn one is not, hence the bigger damage. This is the known flaw of scheduled
sampling: its objective is not consistent ([Huszar 2015, 1511.05101](https://arxiv.org/abs/1511.05101)). The suffix
and multi-pass variants below keep real targets, so they share the flaw; they stay staged but are no longer next.
Next is a fix whose targets agree with its input: the refine pass (idea 3).

## queue87: a refine editor on the shared trunk

Ancestral sampling draws exactly from the model's own distribution, so the flat bottoms are that distribution's fault,
not the sampler's; a fix changes the model or adds one. And the top half alone already read 0.92 on the DINO probe:
drift is part of the gap, local drawing the rest. An editor addresses both.

`EDIT=1`: each step also runs the trunk bidirectionally (a mode vector added) on the clean window with a U(0, 0.5)
share of its inside blocks hidden, and the pixel head refills them pixel by pixel, now also reading the pixels below
and to the right (`nbrs2`). Its targets agree with its input. Every eval adds a `refine` arm: the judged arm's draws,
same seeds and plans, redrawn for 8 rounds of a random 15% of blocks. Sharing the trunk costs about 1.7-2x a step;
prior work that mixes causal and bidirectional objectives in one net (UniLM, UL2) found it neutral or helpful.

Expected within 1-2 minis: the refine arm's lone1 and bottom quarters closer to the reals than the raw arm's, the
probes a few points lower, not 0.5. Raw held-out CE within 0.01 of queue86's. Next:
- refined worse than raw: the editor cannot fix drafts it never saw; train it on the model's own corruptions (BIGFix,
  [2510.12231](https://arxiv.org/html/2510.12231v1)), whose target, real given my errors, is consistent for a
  corrector.
- raw CE up by more than 0.01, or raw critics worse: interference; split the editor into its own copy.
- refined better and still improving with rounds: sweep REF_N and REF_P at draw time.
- either way, the edit pass gets the REPA loss at layer 4 too (left out of queue87 for a clean first read): both
  passes then share an anchor that one predicts from above and the other estimates from all around. If interference
  shows, split the trunk there, each task keeping its own upper 8 layers.

Read (queue87-88, to 1110 train-min): refined draws trail raw ones (dino_fd32 15.2 against 13.8, struct 0.78
against 0.74), and held-out CE stalled at 0.5035-0.508.

## queue88-94: the editor's gradient drowned the pixel loss

A gradient audit (`GAUD`, queue90: each term's trunk gradient on 8 batches of 8 rows, two head picks each) found no
term opposing the pixel loss (every cosine to it positive), but the editor's gradient was 5x the pixel loss's (0.15-0.17
against 0.03) and nearly all noise: its cosine to itself on another batch was +0.010 against the pixel loss's
+0.06-0.08, and the summed gradient ran only +0.36 along the pixel loss. AdamW scales each parameter's step by its
gradient's running size, so the editor's noise shrank the pixel loss's steps. A redrawn mask and pick on the same
batch kept the pixel loss's gradient (+0.84-0.91) and not the editor's (+0.12-0.17): the U(0, 0.5) hiding rate makes
each batch a different task.

`EDIT=0.25` (queue94, from queue90's 46750 save) put the editor's gradient at the pixel loss's size (0.03) and the
sum +0.41-0.45 along it. Three minis, 35 train-min apart:

| | best before | 1st | 2nd | 3rd |
|---|---|---|---|---|
| held-out CE | 0.5035 | 0.5065 | 0.5007 | 0.4987 |
| dino_fd32 raw | 13.8 | 13.9 | 12.8 | 12.8 |
| clip / dino probe | 0.975 / 0.991 | 0.976 / 0.995 | 0.963 / 0.988 | 0.972 / 0.989 |
| dino_fd32 refined | 15.2 | 15.2 | 14.0 | 14.6 |

The held-out-minus-train-window gap held at +0.012-0.013, so data is not short and the crop replay cache (`CCK`)
stays off. Refining still loses to raw. The draw-time share was never measured: queue95 sweeps share x rounds at equal
coverage (3% x 40 to 25% x 4), and the training range then centres on the winner (half to double), since 15% hidden
in one pass already leaves half the hidden blocks beside another, drawn independently (rule 11).

Two side findings: building a batch took 0.31-0.33 s of a ~1.0 s batch, nearly all the SigLIP pass over the crops'
nouns (moving the canvas to a thread saved nothing); and the audit, the thread's queued caption encodings (~38 MB a
batch) and the trainer do not fit together beside its 10.6 GB peak (queues 91-93 ran out of memory), so the audit
runs off.

SELFR's CPU check fails (its rollout draws into a block's outside part); it is gated off, since SELFR is shelved.

## Staged: a draw's drift without a draw's cost (queue85)

A true rollout draws block by block with a KV cache, 16 head steps a block, which would multiply the step time. Two
cheaper ways get most of it, both in `scratchpad/l4_ar.new.py` behind knobs, checked on the CPU, launched by
`scratchpad/queue85.sh`:

1. **A suffix guessed in several passes** (`SELFC=1 SELFK=2`, the default). Every block from a random row on is
   guessed, and pass k reads pass k-1's guesses for the blocks above, so errors compound k deep, as in parallel
   scheduled sampling ([Duckworth 2019, 1906.04331](https://arxiv.org/abs/1906.04331)), where a few passes came
   close to sequential sampling. Each pass costs what queue84's one pass costs.
2. **Few true rollouts** (`SELFR=4 SELFRB=2`): 4 windows a step get 2 block rows drawn free running from the real
   rows above, by the eval sampler, which now stops early (`stop`) and skips the head on forced blocks. The cost is
   the prefix's trunk steps plus 32 drawn blocks on 4 windows, not yet measured on the card.

Order: queue84 first. If its critics hold at queue82's level and the whole draws' bottom still drifts, queue85 runs
option 1 from queue84's end. If that still leaves a gap between whole and top-half-given draws, it adds option 2
(the second launch line in queue85.sh). If queue84's critics rise like queue83's, the guess is not the problem:
go back to queue82's end and the refine pass (idea 3 below).

Not worth trying now: a bigger trunk or more data (rule 10, and queue81 moved CE and not the draws), and a
discriminator correction of the logits (rules 16 and 19). AID-VAR
([2605.24843](https://www.alphaxiv.org/abs/2605.24843.md)) and xAR's noisy context
([2502.20388](https://arxiv.org/pdf/2502.20388v1)) are the closest published fixes for this failure.

## queue95-97: the share sweep, a lost EMA and three arms

The refine sweep (queue95, one checkpoint, the same seeds) lost to the raw draws at every share. Raw read dino_fd32
14.0 and struct 0.741. Refined, 3% x 40 rounds read 15.3 and 0.777, 5% x 23 read 15.2 and 0.793, and 25% x 4 read
16.4 and 0.776. Even with nearly every hidden block's neighbours known, the editor's guess was worse than the raster's,
so the share is not the lever.

Every resume threw the EMA away. `AveragedModel` keeps `n_averaged` on the wrapper, and only `ema.module` was saved,
so the first update after a resume copied the raw weights over the EMA. The raw-to-EMA gap is 0.016 held-out CE, and
the EMA takes about 2,000 steps to rebuild. Queues 82-95 each ran 1,000-3,000 steps, so nearly every eval since q81
read a half-rebuilt EMA. Each queue's first eval read high and then fell. The fall credited to EDIT 0.25 above was
mostly this: q94 went 0.5065 to 0.4987 after its resume, and q87 at weight 1 went 0.5085 to 0.5035 over the same
stretch. The gradient audit stands. queue98 restores the count.

Three arms from one checkpoint (step 49800), 60 train-min each, step-seeded batches, the same EMA reset in each:

| Arm | Steps | Raw CE | EMA CE | dino_fd32 | struct | clip_fd32 | probes clip / dino | noun_f1 |
|---|---|---|---|---|---|---|---|---|
| A: EDIT 0.25, LOOKW 0.1 | 1750 | 0.5131 | 0.4974 | 12.88 | 0.729 | 4.83 | 0.982 / 0.995 | 0.303 |
| B: EDIT 0, LOOKW 0.1 | 2400 | 0.5112 | 0.4969 | 11.69 | 0.752 | 4.97 | 0.987 / 0.993 | 0.301 |
| C: EDIT 0, LOOKW 0 | 2400 | 0.5068 | 0.4944 | 11.24 | 0.729 | 4.50 | 0.972 / 0.991 | 0.321 |

The editor costs 1.35x a step and bought nothing at equal train time. The look head costs no time, but 0.0044 raw CE
over the same 2,400 steps, and it gained no critic. Both are off. A single full eval moves struct by about 0.02 and
dino_fd32 by about 1, so B against A on the draws is a tie, and C leads or ties on every critic.

## queue98-99: the flatness is a loop, and pushing on it adds noise

Without the editor and the look head, and with the EMA kept, held-out CE fell from 0.4944 to 0.4839 in 4 train-hours.
The draws held at dino_fd32 10.8-11.4, struct 0.71-0.73 and probes 0.974/0.991. Read row by row
([prefix_by_row.py](../../../../../probes/palette/prefix_by_row.py)), the first rows drawn below a real top half keep
93-99% of the reals' colour changes. Within 8 rows of its own they keep about 87%, and the whole draws keep 84-89% at
the top and 68-85% at the bottom. A flat row predicts a flat row, so a small under-draw compounds.

queue99 drew the same checkpoint six ways. CHB is a draw-time penalty on the logit of the left pixel's colour:

| Draw | lone1 (reals 0.055) | whole rows / reals | dino_fd32 | struct | clip_fd32 | probes clip / dino |
|---|---|---|---|---|---|---|
| T 1 | 0.040 | 0.84-0.89 | 11.52 | 0.729 | 4.37 | 0.975 / 0.994 |
| T 1.05 | 0.076 | | 14.00 | 0.707 | 5.15 | 0.979 / 0.996 |
| T 1.1 | 0.146 | | 18.78 | 0.838 | 6.21 | 0.982 / 0.996 |
| CHB 0.25 | 0.092 | 1.23-1.64 | 12.96 | 0.701 | 4.70 | 0.972 / 0.994 |
| CHB 0.5 | 0.174 | 1.65-2.80 | 14.76 | 0.850 | 6.05 | 0.980 / 0.996 |
| CHB 1 | 0.373 | 2.72-3.77 | 17.06 | 0.972 | 8.84 | 0.994 / 0.998 |

The loop runs both ways: CHB 0.25 overshoots the reals by 23-64%, and its error also grows down the image. Every
push added isolated pixels (lone1 up 2-9x) before it added edges, and no setting improved dino_fd32 or clip_fd32.
The missing changes are structured (the edges of shapes), not a uniform rate, so a draw-time push treats the wrong
thing.

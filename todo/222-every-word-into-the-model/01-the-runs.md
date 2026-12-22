# The runs of 222

part 1 of [222. Every row its own caption, and every word into the model](../222-every-word-into-the-model.md): the
fork gate, the legs, the captioning jobs, and the probes and ladders that read each run, in order.

**The fork reads as its parent.** `probes/palette/one3_words_fork.py` on lr_x04_taste (32 bench rows, tags-only
captions, paired by row): the fork's held CE minus the parent's on no caption, pix +0.00000 [-0.0000001,
+0.0000001], pal -0.00004 [-0.0001, -0.000003], plan -0.00005 [-0.0002, +0.00004]. The parent's own caption vector
reads pal -0.031 [-0.065, -0.003] and plan -0.174 [-0.416, -0.018] against no caption: what the words must win back.

**The run starts before the captioner ends** (owner, 2026-12-18: the noun lists are a fair caption, and a start on
them compares the architectures alone). Every whole image and encoded window trains (`Data.words_pool`). A row the
captioner has not reached yet trains on its tags alone. Each merge of new captions is swapped into the VM
(`hf_ctl.py`'s `PAD_KEEP`), and the trainer reads it again within two minutes. Evals report `cap_have`, the bench's
share with a caption: an eval before the bench's captions land reads tags only, so it is not comparable to one after.
The first cache is the bake-off's 700 q4 captions, 23 of them bench rows. The run went up on a Colab T4 at 06:48
UTC: FH 6, an eval every 120 train-min, about 10 CU.

**The first leg (2026-12-18).** Captioning job 1 (250k rows, the bench among them) merged at 08:54. That left 9.3%
of the training rows captioned and all of the bench. Two things followed:
- *A torch.compile crash.* The longer word lists made the dynamic graph's backward fail a stride check (09:05), and
  the retry ran eager. Fix: the encoder pads a batch to a 32-token bucket, the net compiles static, and `--fit`
  measures the longest caption.
- *The eval read sentences the run had not trained on.* At 3720 train-min, against the parent's 3600:
  - captioned DINO FD32 34.3 (27.4), CLIP 12.9 (10.0);
  - follow top5 0.027, at chance, while the reals' own captions read 0.859.

  `probes/palette/words_cond.py` measured it at step 211224 (raw weights, 64 bench rows, paired by row; CIs 95%),
  after 800 steps on tags alone:
  - tags against no words: front1 −1.25 [−1.56, −0.92], plan1 −0.82 [−1.69, −0.12];
  - the sentence alone against tags: front1 +1.62 [+1.20, +2.02], plan1 +2.77 [+1.59, +3.53]. That is worse than no
    words at all (plan +0.23 [+0.11, +0.37]).

  At step 211916 (the first leg's end, about 650 steps at 9% sentences) the same probe reads:
  - the sentence alone against tags: front1 +0.52 [+0.29, +0.76], plan1 +0.65 [+0.17, +1.29];
  - against no words it now helps: front1 −0.90 [−1.15, −0.64], plan1 −0.83 [−1.71, −0.19];
  - sentence and tags against tags: front1 +0.07 [−0.07, +0.21], level within about a sixth of the tags' own gain.

  The path works, and a sentence it has not trained on misleads the plan, less with each step of exposure. So run2 forks
  the first leg's last.pt (step 211916, 10:31) with `train.cap_share` 0.5: half of each draw, and of the taste
  tilt's, from the captioned rows.

**run2 (2026-12-18, 10:31 to 16:35).** One reclaim at 3923 train-min cost about 100 steps. It ended at step 214085,
3960 train-min. Its evals, beside the first leg at 3720 and the parent at 3600:

| metric | parent 3600 | 3720 | 3840 | 3960 |
|---|---|---|---|---|
| captioned DINO FD32 | 27.43 | 34.30 | 29.16 | 28.82 |
| captioned CLIP FD32 | 9.96 | 12.88 | 10.73 | 9.63 |
| stat_gap | 0.731 | 0.904 | 0.723 | 0.751 |
| struct AUC | 0.765 | 0.739 | 0.740 | 0.736 |
| named AUC | 0.700 | 0.746 | 0.699 | 0.696 |
| follow top5 (reals 0.859) | 0.079 | 0.027 | 0.070 | 0.070 |
| held plan1 / front1 | – | 2.24 / 2.21 | 1.64 / 1.58 | 1.56 / 1.43 |

Oversampling the captioned rows undid the first leg's loss within 120 train-min, and CLIP FD32 ends below the
parent's. The draws do not follow their captions any better: follow top5 stays at the parent's level, far from the
reals'. Most training rows still carry only tags, so the full test of the path waits for the remaining captions.

**Next (owner, 2026-12-18).** Colab stays off until captioning jobs 2 and 3 are merged. Then the next run forks
run2's best.pt on the merged captions, with follow top5 as its yardstick.

**Captioning job 2 (2026-12-18, 08:50 to 20:05).** It wrote 381,656 captions in 11.2 h (34k rows/h on two T4s) and
missed 18,344 rows, all in its last shard. The merge holds 632,333 rows, so 581,890 of the 753,667 windows have a
caption (77%). It is on HF as `pad-data` `v3/caps.npz`, with each job's raw jsonl in `v3/caps_raw/`. Job 3
(dataset `pad-cap-2`) holds the 171,777 windows left: shard 025's misses, listed by `done.json`, plus order rows
650,000 to 803,433. It caps itself at 7 h. Kaggle refused it at 20:26: the weekly 30 GPU-hours were used up. A loop
retries the push every 20 minutes until the quota resets.

**Where run2 loses the caption (2026-12-18, 21:11 to 22:34, the last 1.8 CU).** Two reads of run2's best.pt, 3960
train-min. The first is `probes/palette/words_cond.py` on the CPU: 64 bench rows, raw weights, paired against the
first leg's end at 211916. Sentence alone against none: front1 −1.18 [−1.45, −0.92] (was −0.90), plan1 −1.32
(−0.83). Sentence against tags: front1 +0.17 [−0.10, +0.42] (+0.52), level with the tags; plan1 still +0.66.
The sentence's gap to the tags closed two thirds in ~2,000 steps at half the draw captioned. The palette barely
reads any text: pal −0.05 under the sentence, −0.07 under tags. The second is `one3_ladder.py`, which now reads a
words recipe, on a T4 (`colab/run_ladder_words.sh`, then the L4 swap). The 256-row bench at the eval's sampler,
follow on the sentence, paired by row:

| rung | top5 | MRR | DINO FD32 | against L0 |
|---|---|---|---|---|
| L0, the free draw | .078 | .065 | 29.3 | |
| L4, the real plan | .129 | .100 | 20.8 | +.051 [+.004, +.098], not material |
| L5, the real plan and palette | .438 | .323 | 19.3 | +.359 [+.293, +.426], material |
| reals | .859 | .737 | | |

- **The drawn palette is where the caption is lost.** The real plan buys most of the realism (DINO 29.3 to 20.8)
  and little follow. The real palette on top of it buys follow (.129 to .438) and little DINO. On the sheet
  (`pad-runs` `words/run2/ladder/s32/sheet.png`; columns real, L0, L5, L4), L4 has the real layout in the wrong
  colours, often magenta or purple. The sentences name colours, so the ruler weighs colour heavily, but the
  colours a caption names are part of following it.
- **This overturns 221's branch 1 for the words model.** On one3_pyr13's vector ruler (reals .438) L5 bought
  nothing. The sentence ruler (reals .859) resolves the palette's share. On one3_pyr13, rm2 at L5 read .091 at 252
  rows (CPU, `scratchpad/sched/b252`), so the remasking sampler was dropped from this run for the L4 rung.

**The palette probe (2026-12-18, CPU; owner: hold run3 until it reads).** `probes/palette/words_pal.py`, 64 bench rows,
the palette wholly hidden. Slot 0 (the commonest colour) reads 4.5 to 4.7 nats a channel (uniform 5.55), its expected
colour 113 to 134 RGB from the real one. The sentence's gain, front state (everything hidden), raw weights:

| slot, caption − none | 211916 (first leg's end) | 214085 (run2's best) |
|---|---|---|
| s0 | −0.137 [−0.246, −0.048] | −0.227 [−0.351, −0.116] |
| s1 | −0.096 [−0.181, −0.023] | −0.248 [−0.355, −0.142] |

- **It learns, at the plan's pace and from a low base.** Over the same ~2,200 steps plan1's gain grew 60% (−0.83 to
  −1.32), slot 0's 65% and slot 1's 160%. Not blind: no structural block.
- **The headroom is large.** 98% of bench sentences name a colour. The nearest named one (a 45-word lexicon) sits 101
  RGB from slot 0, against 137 for the training mean and 128 for the net; on 4,000 training rows 84 against 148. A
  ridge from the mean Qwen3 state reads 126: the net matches a linear read, a sixth of the named colours' headroom.
- **Why slowly:** under the recipe's masks slot 0 takes 1.7% of the palette term by token, 44% by pixel (`--share`,
  256 rows). So run3 trains with `train.pal_area` 0.5 (owner): half the term by pixel, slot 0 at ~23%.

**run3 (2026-12-19, 01:00 to 09:29).** It forks run2's best.pt (3960 train-min) for FH 6 with `train.pal_area` 0.5,
on the merge of captioning jobs 0-2, with job 3's merge (804,110 rows, 0.298 of the training rows, the whole bench)
swapped in at 05:20. It ran 3960 to 4134 on Colab (paid, then free), then 4134 to its 4320 end on Kaggle's free T4 x2,
the evals on the second card (`kg_session.py`; its 4320 eval matched the trainer's own to the last digit). At the end,
against run2's end: held pix 0.1675 (0.1671), pal 1.1475 (1.1405, now a different weighting than the one trained),
plan 1.0232 (1.018), DINO FD32 28.17 (28.82), struct AUC .758 (.736), taste 1.89 (1.83). Flat.

**Its ladder** (`colab/run_ladder_words.sh` on Kaggle, 256 bench rows, the eval's sampler, `pad-runs`
`words/run3/ladder/s32/`), paired by row with run2's by `probes/palette/ladder_pair.py`:

| rung, follow top5 | run2 | run3 | run3 − run2 |
|---|---|---|---|
| L0, the free draw | .078 | .137 | +.059 [+.012, +.109] |
| L4, the real plan | .129 | .164 | +.035 [−.012, +.082] |
| L5, the real plan and palette | .438 | .430 | −.008 [−.074, +.055] |

- **The free draw follows better while every loss and FD is flat.** The palette's share (L5 − L0) narrowed from
  .359 to .293: a sixth of it in 360 train-min. L5 holds, so what moved is the drawn palette and plan, not the
  pixels. The sheet reads as run2's: L4 the real layout in wrong colours, L5 close to the real.
- **The CPU probes agree** (64 rows, raw weights; 211916 / 214085 / 218085). `words_pal.py`, caption − none, front
  state: s0 −0.137 / −0.227 / −0.297 [−0.473, −0.142], s1 −0.096 / −0.248 / −0.382 [−0.517, −0.252]. Slot 0's
  expected colour sits 126 RGB from the real one (a named colour: 101). `words_cond.py`: plan1 sentence − none
  −0.83 / −1.32 / −1.61 [−2.60, −0.27], front1 −0.90 / −1.18 / −1.35 [−1.64, −1.08]; sentence − tags +0.52 / +0.17 /
  −0.07 [−0.34, +0.19], the sentence now level with the tags it replaced.
- **Read:** the caption is still being learned at a steady pace, palette and first plan steps both, with no sign of a
  block; the held losses do not show it. Whether pal_area sped the palette up is not separable: s0's gain grew no
  faster than in run2. The L0 rung repeated the eval's own draws (same rows, same seed): the next ladder reads L0 from
  the eval instead of drawing it again.

**run4 (2026-12-19, from 12:05).** It forks run3's end for FH 12 on the same recipe and data, in three 5 h sessions
on Kaggle's T4 x2 (`kg_ctl.py`; the evals on the second card), at a constant 1.2e-4 with the last quarter annealed.
Its evals against run3's end (256 bench rows; follow top5 moves about ±.04 between evals, DINO FD32 about ±1):

| eval | follow top5 | DINO FD32 | CLIP FD32 | struct AUC | stroke AUC | stat_gap | held pix / pal / plan |
|---|---|---|---|---|---|---|---|
| m4320 (run3's end) | .137 | 28.17 | | .758 | .761 | .846 | .1675 / 1.148 / 1.023 |
| m4440 | .141 | 28.36 | 10.34 | .741 | .782 | .615 | .168 / 1.144 / 1.014 |
| m4560 | .129 | 28.90 | 10.02 | .754 | .804 | .683 | .168 / 1.143 / 1.020 |
| m4690 | .121 | 27.51 | 9.62 | .704 | .768 | .516 | .168 / 1.138 / 1.013 |
| m4810 | .129 | 28.40 | 9.54 | .718 | .772 | .472 | .167 / 1.144 / 1.010 |

- **Flat within noise at the constant rate, as expected after the fork.** run3 ended annealed to 0 and run4 went
  straight back to 1.2e-4, which gives part of an anneal's gain back. The trainer's held probe moved ±0.2% over the
  first session (2.3405 at the fork, 2.3297, 2.3355, 2.3306). The fair read is run4's own annealed end against
  run3's, on the ladder. CLIP FD32 fell at each eval (10.34 to 9.54) and stat_gap from .615 to .472; neither has
  a measured noise floor here, so neither is a finding yet.

**The front gaps** (`probes/palette/one3_front_gap.py`, 256 bench rows, run4 at 4615 train-min, EMA weights): each
row's CE under the next row's sentence minus under its own, at each group's first state.

| state | mean gap, nats | 95% CI | quantiles 10 / 50 / 90 | rows below a margin |
|---|---|---|---|---|
| plan, everything hidden | 2.398 | [2.189, 2.616] | 0.280 / 2.336 / 4.796 | 25% below 1.0, 37% below 1.5 |
| palette, everything hidden | 0.336 | [0.280, 0.393] | −0.078 / 0.243 / 0.847 | 51% below 0.25, 74% below 0.5 |
| palette, real 1 x 1 and 2 x 2 given | 0.238 | [0.198, 0.278] | −0.061 / 0.172 / 0.649 | 61% below 0.25, 83% below 0.5 |

The plan's gap falls from 2.98 at the 1 x 1 level to 2.05 at the 16 x 16 one. The pooled path read 1.99 on
one3_pyr13 at 2355 train-min. The palette's gap is a seventh of the plan's, and 10% of rows read the other sentence
as the better fit for their colours. This is the follow gap the ladder found in the drawn palette.

**run5 (prepared 2026-12-19, owner: "start with front-only contrastive for palette and plan").** It forks run4's
annealed end for FH 12 (`colab/run_words.sh`, `LEG=run5`), with:
- `contrast_front` 1, `contrast` 1.0 with margin 1.5 (acts on 37% of the plan's rows), and `contrast_pal` 1.0
  with margin 0.5 (74% of the palette's). Each term reads its own group's first state: the plan where every code is
  hidden, the palette where every channel is, with the coarse codes drawn so far given, as the draw has them.
- No soft plan targets (owner 2026-12-19: "drop the soft plan targets"): their optimum is the data smeared by
  their kernel, so a draw would pick a neighbouring code about a fifth of the time on the coarse levels. The tree
  leg below is the exact version.
- **A kill-gate in the first session** (`kg_session.py`, `PAD_GATE_*`): the probe reads the init on GPU 1 while the
  trainer starts, then the first `last.pt` past +30 train-min, paired by row. If neither term's change has its lower
  95% bound above what training alone moves it in 30 min, the trainer stops and `kg_ctl.py` ends the leg.
- **Yardstick:** free-draw follow top5 and the ladder's L0, paired against run4's end, with `cap_dino_fd32` no more
  than 1.0 worse. A term that pushes the other sentence's CE up instead of its own down shows as held CE rising.

**The tree leg (built 2026-12-19, owner: "build the pca quantised version of it directly now", on a free Colab
T4).** Every plan level's head becomes a hierarchical softmax over a PCA tree of its centres (`arch.tree`,
`TreeHead`, `pca_tree`). The codes are split at the median of their first principal component, then each half the
same way, so a code is 5 to 10 binary digits, the widest direction in centre space first. Each digit is a logistic on
the cell's state by its node, so log p(code) is a sum down its path. The CE stays the code's exact likelihood, and
held plan CE reads as the flat heads' does. Each node learns from every code under it, so a near miss still trains
the shared prefix. That is the partial credit soft targets gave, with the optimum left at the data.
- **Init** (`probes/palette/one3_tree_grow.py`): a tree head cannot copy a flat head's weights. Each tree head is fitted
  to run4's flat head on run4's own states at 12,000 training rows' phase A cells (CE against the flat probabilities,
  the net and its EMA each to their own). The script prints what the fork gives up at step 0: each level's KL and
  both heads' CE on the true codes.
- **The pairing:** it forks run4's session 2 end (step 225067, 4879 train-min) to run4's own end and decay
  (`LEG=tree`), so it pairs with run4's session 3. Held CE is read every 10 train-min and there is one draw eval at
  the end.
- **Yardstick:** held plan CE per level at matched train-min against run4's probe lines, and the end eval's follow
  and `cap_dino_fd32` against run4's end.

**run4's end (2026-12-20, step 227074, 5040 train-min, after the decay):** follow top5 .160, top1 .055, DINO FD32
29.80, CLIP FD32 9.93, struct AUC .741, stat gap .728; held pix / pal / plan CE .168 / 1.137 / 1.008. Against the
three evals before it (4690-4928), follow is up and DINO FD32 and stat gap are down by about one noise width each,
and held CE is flat through the decay (the 10-min held probe rose by 0.001 an hour). The decay bought nothing
measurable.

**run5's gate bars (set 2026-12-20):** `one3_front_gap.py` paired by row from run3's end (4320 train-min) to run4's
last.pt at 4615 moved the gaps by plan +0.047 [+0.016, +0.078], pal0 +0.025 [+0.011, +0.041], pal2 +0.026
[+0.013, +0.039]. That drift over 295 train-min, scaled to 30, is the bar:
`PAD_GATE_MIN=plan:0.005,pal0:0.0025,pal2:0.0026`, at `PAD_GATE_AT=5070`, against run4's end. run5 went to
Kaggle at 03:24.

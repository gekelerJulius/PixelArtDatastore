# What could still stop one3_pyr13 following its caption (review, 2026-12-16)

previous: [captions, the carried map, and the move to Colab](41-captions-and-the-carried-map.md) ·
[index](../8-any-vs-raster.md) · oracle ladder: [todo 221](../../../../../todo/221-where-the-caption-is-lost.md)

The owner (2026-12-16): what structural weaknesses remain, beyond training longer, for example the caption squashed
into one vector, and the model having only very indirect pressure to follow the caption? This review lists the
reasons the design might not reach caption following however long it trains, each with a mechanism and a fix. It
leaves alone what the owner has settled: the decay tail and its taste fork, a window described by its own pixels
(2026-12-12), text_share 0.75, the contrastive A/B queued after the main run, and the 60 h budget.

## Where the run stands

lr_x04_tail at 2520 train-min (`ev2520`, deploy draw, cfg 2, 252 bench rows with a caption). The floors come from two
disjoint real sets on the same bench, read at 2355 train-min (a session script; it is not in `probes/`
yet, so treat the floors as provisional):

| metric | draws | real-vs-real floor | gap |
|---|---|---|---|
| cap_dino_fd32 | 27.1 | 3.52 | 7.7x the floor |
| cap_clip_fd32 | 10.4 | 1.36 | 7.6x |
| cap_struct_auc | .771 | .475 | +.30 |
| cap_stat_gap | .632 | .243 | +.39 |
| cap_lone1 | .025 | .022 | at the floor |
| cap_follow_top5 (own caption in the top 5 of 252) | .083 | reals .444 | 19% of the reals' (chance .02) |

Caption following has the largest gap relative to its yardstick: the draws find their caption at four times chance,
the reals at 22 times chance. Held CE still falls (-0.15% an hour at LR 1.2e-4 before the decay), and the sheets
improve by eye (owner), so this run is not finished learning (rules 10, 88).

**Stage isolation** (todo 221, CPU at 2355): given the real plan and palette, the pixels read no condition at all
(own minus shuffled caption 0.0000 nats). The caption carries 65% of the image vector's gain at the 1 x 1 code, 58% at
2 x 2, 56% at 4 x 4, and 33-41% at the 8 x 8 and 16 x 16 levels. The ladder on the GPU (L0, L1, L4, L5) says which
commitment loses it in a free draw. It runs at the 2700 switch.

**Eval tiers**: held CE for every group, every 10 train-min, a few seconds. The draw suite runs every 180 train-min
and costs 1.1-1.3% of card time (`eval_share`), against a 10% budget. The ladder and the multi-seed reads are rare, at
milestones. The suite's noise is ±.07 on follow top-5 at 252 rows (the MDE in todo 221). That is near the whole
change since 2160 (.083 → .079 → .083), so the follow trend needs the multi-seed read, not single evals (rule 35).

## Findings, ranked by value per hour

### 1. Four in five training rows get a caption deploy never gives: nouns read off their own image

- **What**: a window row's caption (`Data.caption` under `crops()`, 80% of rows) averages the "It shows <noun>."
  vectors of up to 12 tags, which the noun head reads off the window's own SigLIP2 vector. Deploy gives a
  description.
- **Evidence**: `probes/palette/one3_cap_struct.py`, 761 local rows (627 windows, 134 whole images):

  | | windows (noun bag) | whole images (composed) |
  |---|---|---|
  | share of the 9.77M training rows | 80.1% | 19.9% |
  | own image in the top 1 / top 5 of 134 by caption | .19 / .38 | .49 / .67 |
  | mean pairwise cos of the caption vectors | .957 | .675 |

  A linear probe tells the two kinds apart at AUC .87. Of whole images, 52% have a description (`desc`), 21% a
  title, and 100% tags.
- **Why it blocks**: the caption path learns mostly from a narrow, template-dominated input that names nouns only:
  no colour, pose, layout or style. Its errors are the image vector's own, so it is rule 15's read-back in miniature.
  Deploy-type captions reach 10% of all rows at text_share 0.5, and 15% in the taste fork. The bench is 84% windows,
  so cap_follow mostly grades noun-bag following too.
- **What the model makes of each kind** (`probes/palette/one3_cap_given.py --kind`, 2355 checkpoint, 128 bench rows a
  kind, nats at the 1 x 1 code; no interval):

  | | windows (noun bag) | whole images (composed) |
  |---|---|---|
  | none minus own (what the caption gives) | 1.43 | 0.96 |
  | own minus image (what it still lacks) | 0.63 | 0.67 |

  The noun bag gives the coarse code *more* than the composed caption, and both stop about as far short of the image
  vector. Its weakness is what it cannot say (colour, pose, style, layout) and that deploy never sends it, not a
  weaker hold on the top code. The tags come off the window's own SigLIP2 vector, so part of that 1.43 is rule 15's
  read-back of the image.
- **Fix (structural)**: caption windows from their pixels with a real captioner, the florence2 detailed caption that
  already gives the whole images their `desc`. That keeps the owner's own-pixels rule. Give the window its source's
  composed caption as a separate context token (finding 2); the geo token already says where the window sits.
  Cheaper fallbacks: draw caption rows from whole images more often (1.95M of them, seen ~1.3 times each so far), and
  encode a window's nouns as one sentence rather than as an average of templates.
- **Cost**: florence2 on the 755k encoded windows is roughly 10 T4 hours (estimated, not measured; read its rate on 1k
  windows first). The whole-image share is a few lines and a warm start.

### 2. The caption is pooled twice before the model sees it, and enters as one token

- **What**: each caption part is SigLIP2's pooled vector, and the parts (title, view, desc, tags, author) are summed
  into one vector. It enters as one token among 1,091, read only through self-attention.
- **Evidence**: contrastive encoders' pooled vectors behave like bags of words. On binding and word order, CLIP-style
  models sit near chance (Yuksekgonul et al. 2023, "When and why vision-language models behave like
  bags-of-words"). Imagen's ablation found cross-attention over the token sequence clearly better than mean- or
  attention-pooled text embeddings (Saharia et al. 2022). SD3's MMDiT reads the token sequence in joint attention.
  Ours: the model reads the 1 x 1 code from the caption at 1.51 nats (2355), where an MLP fitted on the same vector
  reads 2.32 ([part 40](40-commitment-noise-and-the-coarse-code.md)), and the image vector reads 0.84. The model
  already extracts more than the vector gives a classifier. So at the top it is the vector that bounds, not the path.
- **Why it blocks**: "a red knight with a blue shield" and "a blue knight with a red shield" pool to near the same
  vector, and summing the parts also loses which part said what. Attribute and relation following cannot be learned
  from an input that does not hold them.
- **Fix**: (a) each part as its own token, with a part embedding and the current per-part drop (`KEEP`). It needs no
  new storage, adds about 6 tokens, and warm-starts with zero-initialised projections. (b) the principled one: the
  text tower's per-token states (up to 64 a part) as tokens in the joint sequence, computed on the card each step. It
  needs the caption strings on Colab. (a) first, since it fixes the second pooling at almost no cost; (b) when (a)
  shows the path pays.
- **Cost**: (a) ~40 lines, warm start, read in a few hundred train-min. (b) ~100 lines plus data plumbing, and about
  +10% step time (estimated: the ~400M text tower on 64 x 64 tokens a step).

### 3. The loss asks for the caption only through the few nats it explains of the coarse codes

- **What**: CE rewards the caption only for the codes it predicts. Once a code is drawn, the finer levels and the
  pixels follow the code (stage isolation above).
- **Evidence**: own minus shuffled caption at 2355: 2.82 nats on the 1 x 1 code, .70 a cell at 2 x 2, .42 at 4 x 4,
  .09 at 8 x 8 and .015 at 16 x 16. That is about 22 nats an image summed over the cells. A 128 x 128 image's pixel
  CE alone is ~2,700 nats (.167 a pixel). The caption is under 1% of what the loss trains, and the draw then
  conditions on its own codes.
- **Why it blocks**: a draw whose first codes miss the caption is still a likely image, so CE does not penalise it.
  A slip in the first commit carries through every later step (rule 89).
- **Fix**: in flight are plan search (todo 221's rung P: keep the drawn top the caption explains best), the
  contrastive front term (A/B after the main run), and cfg 2 (rule 77). The structural step after them is a reward
  on whole draws for following their caption, with a judge outside the condition's feature space. Rule 18 bars the
  SigLIP-based cap_follow as that judge. Train it as DDO's categorical form (rule 59), with a KL brake and a critic
  that keeps learning (rule 57).
- **Cost**: days. Propose it once the ladder and the A/B have read.

### 4. The condition enters by attention only

- **What**: no block is modulated by the condition (`Block` in `pad/gen/one.py` is a plain pre-LN block). Taste,
  place and caption are three tokens.
- **Evidence**: DiT (Peebles and Xie 2023) compared four ways in: in-context tokens were the worst, adaLN-Zero the
  best, by about half the FID at equal steps. Against that, finding 2's evidence says the path is not the bottleneck
  at the 1 x 1 code. It is untested at the finer levels.
- **Fix**: zero-initialised adaLN shift and scale from the pooled condition in each block (function-preserving, so
  a fork reads as its parent), ~6M parameters at 2d a block. Pair it with finding 2.
- **Cost**: ~30 lines, a fork, an A/B of a few hundred train-min.

### 5. Image-vector rows share the caption's input projection

- **What**: 50% of caption-bearing rows (25% in the fork) give an image vector through the same `s.sig` Linear as
  captions.
- **Evidence**: cos(caption, own image vector) is .096-.116 here. SigLIP's text and image vectors sit in separate
  cones (the modality gap, Liang et al. 2022).
- **Why it blocks**: the path learns features from the richer image vector that captions never activate (rule 15).
- **Fix**: a separate projection or a kind embedding, or text_share 1.0 at the next fork. An unCLIP-style prior is
  needed only if image vectors are wanted at deploy.
- **Cost**: a few lines, at the next fork.

### 6. The follow judge is the condition's own encoder, on a bench of noun bags

- **What**: cap_follow ranks by SigLIP2 among the bench's captions. 84% of those are noun bags, and about 40 rows are
  whole images.
- **Why it blocks**: it grades noun-bag following, and a generator can pass it with SigLIP-specific cues (rule 18 in
  spirit). It cannot see the gain from finding 1 or 2 on whole images.
- **Fix**: split cap_follow by kind, add a whole-image caption bench of at least 256 rows, and add a second judge from
  another family for the whole rows.
- **Cost**: ~20 lines, a small eval share.

## Looked at and cleared

| suspicion | verdict |
|---|---|
| A text-aligned top code would be easier to name than DINO's | null at this n: a caption explains .134 nats [.121, .149] of the DINO 1 x 1 code and .167 [.152, .185] of a SigLIP-32 k-means code; as a share of the image vector's own, .20 against .16 (`one3_cap_struct.py`, 761 rows; the fit is weaker than the model's 1.24 nats, so read the comparison, not the levels) |
| Pixels ignore the caption | correct: the plan and palette carry it (rule 7) |
| Sampler, carried map, t schedule | settled by rules 92, 13 and pyr13's texp |
| Eval share | 1.1-1.3% of card, well inside 10% |
| Data passes | ~1.3 a row (196k steps x 64 / 9.77M): not data-starved, so mirrored plans (`batch()`'s ponytail) are low value |
| Capacity (45.8M, d 512) | rule 10: judge once the draws stop moving; they still move |
| LR | the decay tail runs (rule 50) |
| EMA | 0.999, a ~1k-step horizon against 196k steps |

The 30-line brainstorm also covered these, with no mechanism found or no cheap check: taste and geo token coverage,
the CLEAR token, palette slot order (rule 81's ordering holds), window edges, the train/held split by group, the KEEP
drop rates, cfg on all groups, author tags leaking identity, the 64-token SigLIP limit (segments are short), the
plan's 16 x 16 resolution, the crop replay's 755k-window subset (bias towards early-visited windows), the taste tilt
by own score, the detail branch, gradient clipping, micro-batch BN-free safety, the KV and attention masks (none:
full attention), Colab reclaim and resume (restores the EMA and the optimiser), and leakage between bench and train.

## What matters most, and what to do

Findings 1 and 2 are one weakness: what the model is told is far less than deploy can say, so no training length or
loss can teach the model to follow what it never reads. The cheap structural pair is whole-image captions on more
caption rows plus the parts as separate tokens. Both are reversible warm starts. Finding 3 is the pressure problem
the owner named. Plan search and the contrastive A/B are its cheap probes, already queued; the reward is the
structural step if they pay. Findings 4-6 come after.

Nothing was changed on the card by this review. The ladder's result at 2700 still decides the refork (todo 221).

## How the decay tail ended (3600 train-min, 2026-12-18)

lr_x04_taste ran the decay from 2700 to 3600 train-min (step 196,275 to 210,424). Its LR fell linearly from 1.2e-4
to 0 on the taste fork's data: tilt 0.5 to taste 3.0, caption share 0.75. The final `last.pt` is on HF
(`pad-runs`, `one3_pyr13_colab/lr_x04_taste/`). The suite drew 252 bench rows, with cfg 2 on the deploy draw:

| metric | 2700 | 3060 | 3420 | 3600 |
|---|---|---|---|---|
| held_pix_ce / pal / plan | .1672 / 1.071 / .830 | .1669 / 1.071 / .828 | .1667 / 1.066 / .823 | .1665 / 1.065 / .822 |
| dino_fd32 / clip_fd32 (no caption) | 27.6 / 10.5 | 25.7 / 9.4 | 27.1 / 10.0 | 24.5 / 9.2 |
| cap_dino_fd32 / cap_clip_fd32 | 27.6 / 10.7 | 26.1 / 9.6 | 27.6 / 9.7 | 27.4 / 10.0 |
| cap_struct_auc / cap_stat_gap | .753 / .640 | .776 / .701 | .774 / .721 | .765 / .731 |
| cap_follow_top5 (chance .02) | .079 | .056 | .079 | .079 |
| cap_taste_mean | 1.81 | 1.86 | 1.88 | 1.86 |

Held CE fell 0.4% (pixels), 0.6% (palette) and 1.0% (plan) over the tail. The uncaptioned draws gained the anneal's
usual size at the last eval only: DINO 27.6 to 24.5, against g1d's 27.9 to 24.9. Single evals wander by about ±1.5
(3060 read 25.7), so the drop is about two of those spreads. The captioned draws did not move: cap_dino 27.6 to 27.4.
Caption following stayed at four times chance, inside the suite's ±.07 noise at every eval. The taste tilt moved the
draws' taste by +.05 (captioned) to +.12 (uncaptioned, 1.75 to 1.87), far short of the 3.0 it tilts toward.

Rule 50 holds: the tail paid where the model already knew the target. It did not touch caption following, so the
caption gap is not an LR artefact. The tail's end leaves finding 1-2's structural fix as the next run: every row's
caption from its own pixels, every word into the model (todo 222, `one3_words`).

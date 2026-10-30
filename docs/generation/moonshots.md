# Stop tuning, change the regime: the moonshot portfolio (2026-10-29)

The owner, after the time split: "this feels again a lot like small incremental work that does not move anything
relevant". This page agrees with that reading, says why the loop got stuck, and books four bets whose gates are
each a few hours at most. [paradigm.md](paradigm.md) is the previous step back; it is not repeated here.

## Why the loop stalled

* **Sampler-side work has a ceiling of about ±0.05, and we kept spending there.** Weight mixes, time splits,
  guidance ladders, refiners, Potts and palette finishes all landed inside that band (plan-compose-paint.md § 9,
  where-we-stand.md). The two moves that were bigger both changed what the model *learns from*: training on
  retrieval plans (SigLIP 0.869 -> 0.651) and DDO, the one adversarial objective.
* **The generator has barely met the corpus.** A 1 h Iris LoRA run is ~8k scene draws (plantrain2: 24k steps in
  3 h at batch 1), from a 51k-scene pool, out of 5.9M gated rows: 0.14% of the corpus, through a low-rank adapter
  on a prior that draws smooth illustrations (§ 14ke's "grain where reals draw clusters"). The scope doc's own
  rule was to rent a full fine-tune once adapter capacity binds
  ([scope-cloud-question.md](scope-cloud-question.md)), and that question was never asked.
* **The student is compute-bound, not time-bound.** It ran ten ~4 h WSD cycles plus KD, DDO and GAN arms and
  stalled at SigLIP 0.996-1.000 (todo 174). By DiT scaling laws its ~1.2e18 FLOPs is the limit
  ([time-budget.md](time-budget.md)): more hours on one 4070 do not change its regime, more compute would.

## The bets

| | bet | why it could jump, not creep | gate (cost) | kill |
|---|---|---|---|---|
| M1 | **Corpus as the renderer**: rebuild every 8x8 neighbourhood of a draw from real artists' patches (texture optimisation over a bank of real scenes) | if SigLIP's tell is local texture, a draw made only of real patches has none of it; the model then only composes | `probes/patch_real.py` on deploy draws and on the bench's own reals (CPU, ~30 min) | rebuilt deploy SigLIP not below 0.75, or the rebuilt reals already read as fake |
| M2 | **Scale the learning**: rented compute, either a full fine-tune of Iris (3B, does not fit the 4070's 12 GB) or the native student at 100-1000x its 1.2e18 FLOPs | the domain gap is a prior; an adapter run that sees 0.14% of the data cannot overwrite a prior | capacity: the PLAN recipe at LORA_RANK 256 against 64, 1 h each, warm from deploy (`scratchpad/rankgate.sh`, card) | rank 256 not better than 64 on SigLIP at held pixel |
| M3 | **Retrieve, then edit**: start from the best-matching real scene and repaint only what the prompt changes | most pixels are an artist's, so the critics have little to read; retrieval plans were already the biggest gain on file | regional SDEdit of retrieved reals, masked by the prompt-to-patch similarity map (card, 1-2 h) | R@1 under 0.85 or near-copies (image cos ≥ 0.9 to the source) in most draws |
| M4 | **The judge's features as the discriminator**: a projected GAN on frozen SigLIP2 + DINO layers, one-step generator distilled from PLAN (DMD2 + GAN) | it optimises the bench's own feature space with a critic that is refitted continuously, which is what DDO did for its gain | 2 h on scene pairs (card) | SigLIP not 0.05 under PLAN after 2 h at held pixel. **Weak prior:** ADT on DINO and frozen DINO / CLIP rewards moved nothing on sprites, and the student's adversarial head read texture only; DDO is the one critic that worked |

**Order:** M1 first because it is free and decides between M1/M3 (the tell is local) and M2/M4 (it is not). M2's
cloud half needs the owner's OK to spend.

## Results

**M1 is killed by its own ceiling arm** (`probes/patch_real.py`, bank 5.85M 8x8 patches from 1,500 scenes, bench
reals excluded, 3 EM rounds, `scratchpad/patch_real/`):

| arm | pixel | SigLIP | KID | named | R@1 | dither |
|---|---|---|---|---|---|---|
| deploy, as drawn | 0.558 | 0.869 | | | 0.930 | 0.119 |
| deploy rebuilt from real patches | 0.806 | 0.997 | 0.135 | 0.963 | 0.883 | 0.308 |
| the bench's reals rebuilt from real patches | 0.803 | 0.991 | 0.161 | 0.968 | 0.766 | 0.453 |

Rebuilt reals read as fake as rebuilt draws, so the rebuild is itself the tell and the gate cannot say whether the
original tell is local. The contact sheet says why: patches from different scenes do not share a palette (a
10-colour real comes back with 669 colours, a 7-colour one with 1,992) and one-pixel lines (power cables) do not
survive the medoid vote. **What it does say:** local realism without a shared palette and continuous strokes reads
as fake to both critics at once, so coherence across the image, not the realism of each neighbourhood, is what a
renderer has to get right. Keeping the palette fixed is the MaskGIT renderer already on file (§ 14jx, SigLIP 0.838),
so this closes the renderer-side family for now and points the next card hours at M2 and M3.

**The bench cannot tell generation from lookup** (`scratchpad/m3/picks`, plan_prompts' nearest training-pool real
per prompt, centre-cropped and NEAREST to the canvas, scored as if drawn). No model at all beats every generator:

| arm | pixel | SigLIP | KID | named | R@1 | nearest-pool cos p50 | share ≥ 0.9 |
|---|---|---|---|---|---|---|---|
| bench reals (the natural level) | 0.43 floor | 0.475 floor | | | 0.906 | 0.885 | 0.383 |
| retrieved pool real, no model | **0.544** | **0.538** | **0.005** | 0.654 | **0.938** | 0.971 | 0.953 |
| deploy (Iris + DDO, terse) | 0.558 | 0.869 | 0.033 | | 0.930 | 0.883 | 0.406 |
| PLAN 1 h, retrieval plans, 3 / 6 | 0.612 | 0.651 | 0.010 | | 0.867 | 0.887 | 0.414 |

Nearest-pool cos is `probes/novelty.py` (SigLIP2 vectors, the 45k training pool less the bench's reals). Two
consequences. **The goal as written is met by a lookup table**, so novelty is part of the bar from here on: an arm
passes only at the reals' level (share ≥ 0.9 within about 0.1 of 0.383). And the generators are already as novel
as new reals, so the whole gap is quality at fixed novelty. **M3 becomes the frontier between the two corners**:
SDEdit from the retrieved real at full resolution, t 0.5 / 0.7 / 0.85 (`scratchpad/m3.sh`), read on SigLIP against
novelty.

**M3 is dead on both axes.** It is less real than PLAN and less novel than new reals at every noise level read:

| arm (deploy LoRA, SDEdit from PLAN's pick) | pixel | SigLIP | KID | R@1 | nearest-pool cos p50 | share ≥ 0.9 |
|---|---|---|---|---|---|---|
| t 0.5 | 0.749 | 0.777 | 0.021 | 0.930 | 0.943 | 0.875 |
| t 0.7 | 0.761 | 0.849 | 0.033 | 0.883 | 0.919 | 0.695 |

One Iris pass over a real scene takes its SigLIP from the bare real's 0.538 to 0.777 at t 0.5, while the draw stays a
near-copy of the source. So the tell is how Iris renders, and conditioning that hands Iris the answer as a noised
start cannot hide it. t 0.85 was not redrawn after a save crash: it can only land between t 0.7 and deploy, and the card went to R1. This is what moves
the next card hours to pixel references kept clean in context at every step (R1,
[multiref-and-tokens.md](multiref-and-tokens.md)) and to M2's capacity question.

**M2's local gate does not fit the card at this recipe** (`scratchpad/rankgate.sh`, LORA_RANK 128 warm from deploy,
MIN_SIDE 128 / MAX_SIDE 512, 2026-10-29). Two attempts: the first sat near 50% OOM-skipped steps from step 0, and the
restart skipped 571 of its first 2,047 steps (28%, against the 2.5% `MAX_SKIP`'s comment was written for), then died
at 976 s on an OOM in the text encoder, outside the skip handler, before its first 30-minute checkpoint. The peak
was 11.8 GB of the card's 11.6 usable, with 0.6 GB held by the desktop. A run that drops a quarter of its steps,
skewed to the biggest scenes, would not answer the capacity question even if it finished. The fair rerun is both
ranks at MAX_SIDE 384, 1 h each, about 2 h of card. It is queued behind T7 and does not need the owner; the rented
half still does.

**The 384 rerun (`scratchpad/rankgate384.sh`, 2026-10-29) answered half.** Rank 64 trained its hour (8,344 steps), and its
held-out flow loss did not move from the warm start (t 0.1: 0.1278 -> 0.1313, t 0.5: 0.0410 -> 0.0408). On the
retrieved-prompt bench at CFG 3 / STYLE 6 it is worse than the same prompts drawn by the 512 control:

| arm | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|
| R1's REFS=0 control (`s128_refs0_retr_c3s6`) | 0.585 | 0.663 | 0.843 | 0.748 | 0.828 | 0.914 | 0.311 |
| rank 64, MAX_SIDE 384, 1 h | 0.641 | 0.734 | 0.871 | 0.695 | 0.883 | 0.867 | 0.279 |

Rank 128 OOMed at 384 as well (100 skipped steps by step 1,846), so there is still no capacity comparison. A flat
loss at rank 64 fits either reading: the adapter is saturated, or more steps on this data teach nothing. The rerun
uses 8-bit Adam (`OPT8=1`, which takes 1.3 GB of the 3.4 GB rank 128 adds) and is queued behind T8
(`scratchpad/rank128_8bit.sh`); it reads against the rank 64 line above.

| rank 128, MAX_SIDE 384, 1 h, 8-bit Adam | 0.653 | 0.797 | 0.893 | 0.671 | 0.797 | 0.867 | 0.341 |

**Capacity does not bind; the data does.** With 8-bit Adam rank 128 fits (10.9 GB, no skipped steps), and it is worse than
rank 64 on every column but named. Its held-out flow loss rises the whole hour (t 0.1: 0.1278 -> 0.1361 at 30 min ->
0.1408), twice rank 64's drift, and its draws sit nearer their training neighbours (nn cos >= 0.9: 0.422 against
0.359). That is overfitting. The warm start is already at its best held-out point, so more adapter on the 51k-scene
set (`data_128_512_4`, PREF >= 4) memorises it. A rented full fine-tune is more capacity on the same rows and
would overfit faster, so M2 is not worth asking for on this data. The lever M2 named, "an adapter run that sees
0.14% of the data", is the rows: the scene set is a pref-4 slice of a 7.9M corpus.

**The data gate fails too (2026-10-30, `scratchpad/datagate.sh`).** Rank 64 at MAX_SIDE 384 on PREF >= 3.5, 82,789
scenes (about 1.6x the pref-4 set's rows at this size), warm from deploy's ddo LoRA, everything else as the rank 64
arm. The run was OOM-killed by the 48 GB scope at 1,981 s, just after its 30-minute checkpoint: a 2,048-caption
chunk of text states on the host beside an 11.1 GB data pickle (`CHUNK` is now an env var). The checkpoint was
drawn and benched as it stood:

| arm | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|
| warm start, no training (`s128_ddo_retr_c3s6`) | 0.623 | 0.768 | 0.860 | 0.741 | 0.812 | 0.852 | 0.246 |
| PREF >= 3.5, rank 64, 30 min | 0.577 | 0.775 | 0.850 | 0.725 | 0.844 | 0.922 | 0.218 |

Paired against the rank 64 arm on the same prompts and seeds (`bench.py --diff`): pixel ensemble -0.003
[-0.057, +0.053], SigLIP +0.042 [-0.000, +0.082] (worse), R@1 +0.055 [+0.000, +0.109]. The pixel bound is a tie
inside +-0.055, about a third of the 0.15 that separates deploy from the 0.43 floor - not a small enough bound to
call it equivalent, but there is no sign of a gain and SigLIP points the other way. Held-out flow loss rose
again (t 0.1: 0.1187 -> 0.1209 by 30 min). Not resumed for its second half-hour: the curve and the half-way bench
agree, and every arm in this family (rank 64, rank 128, more rows, the warm start itself) sits inside one noise
band on this bench.

**So neither capacity nor 1.6x more rows moves a flow-loss LoRA off deploy.** The adapter has learnt what the
caption-to-image objective can teach it from scenes like these; what stands between deploy and the floor is not
reached by more of the same loss. That points at the conditioning (what the prompt says) and the objective (what the
loss rewards), not the budget, and it is the reason the owner's region plan is tested next.

## The owner's region plan: a gate before any training (2026-10-30)

The owner's idea: an LLM writes the image down region by region (a palette with roles, what sits in each quadrant,
viewpoint and light), and the generator is trained with whole-image SigLIP alignment plus a per-crop SigLIP loss
against each region's text. Two questions come first and need no training (`probes/region_plan.py`): can SigLIP
tell which quadrant text belongs to which crop at all, and does Iris already follow a layout written into the
prompt? qwen3-vl wrote one sentence per quadrant for each of scene128's 128 reals (one minute); the plan goes into
the retrieval prompt as a "Layout." paragraph before the style line (1 of 128 prompts passed the 295-token budget,
by 31 tokens of style line). Scored as a four-way pick: each quadrant crop's SigLIP2 vector against the four texts
of its own image, chance 0.25. 76 of 128 plans repeat a text across quadrants ("empty background" three times
round a centred subject), so the pick is also read on the 52 with four distinct texts.

| arm | four-way pick, 4 distinct texts (n 52) | all 128 | own-minus-other cos |
|---|---|---|---|
| the bench's reals (the plans were written from them) | 0.452 [0.383, 0.522] | 0.379 [0.337, 0.423] | +0.028 |
| deploy LoRA, retrieval prompt (`s128_ddo_retr_c3s6`) | 0.260 [0.201, 0.325] | 0.270 [0.232, 0.310] | +0.006 |
| rank 64, 384, 1 h | 0.293 [0.232, 0.360] | 0.281 [0.243, 0.322] | +0.006 |
| deploy LoRA, retrieval prompt + layout (`s128_ddo_region_c3s6`) | **0.577 [0.507, 0.645]** | 0.424 [0.381, 0.468] | +0.038 |

**SigLIP can read a quadrant, weakly** (0.452 on reals against 0.25), so a crop loss would have something to pull
on. **And Iris already follows a written layout at draw time, with no training**: from chance to above the reals
themselves, because a drawing that obeys the plan literally matches it better than the real it was
written from. Today's draws put nothing where the real did (0.26-0.29, at chance), although the retrieval prompt's
florence2 paragraph already names some positions.

**The cost is realism.** The same draws on the bench, paired against the arm without the layout:

| arm | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|
| retrieval prompt + layout | 0.562 | 0.825 | 0.916 | 0.678 | 0.820 | 0.898 | 0.267 |

pixel ensemble -0.045 [-0.104, +0.014], SigLIP +0.057 [+0.003, +0.114] (worse), named +0.056 [+0.026, +0.088]
(worse), R@1 +0.047 [-0.023, +0.117]. A literal quadrant plan draws a quadrant collage, which neither critic has
seen in the corpus. So the plan is a prompt-following tool, not a realism one, and the realism gap is the thing the
goal is short of. A per-crop loss in training would teach the same literalness harder; it is not booked until the
whole-image gap moves. Kept for later: a plan prompt is how a user would ask for a layout, and the pick above is its
yardstick.

## SigLIP-critic guidance along the trajectory: closed (2026-10-30)

Entry 179. Every training lever sits in one noise band, so the next question was whether the drawing can be pushed
toward the reals at draw time by the critic that marks it. A logistic real/fake head on SigLIP2 vectors was fitted
on data the bench never sees (`probes/siglip_head.py`: T8's bench-banned training scenes against 200 deploy draws of
other prompts). At each solver call with t in 0.3-0.9, x0's native block image takes one normalised step up the
head's gradient (`probes/iris_palsample.py GUIDE=<step>`; SigLIP's frozen vision tower alone, 2.3 GB beside Iris,
0.07 s a step). DINOv2-S is the check against gaming the head (`probes/dino_c2st.py`).

| arm (paired against `s128_ddo_retr_c3s6`) | pixel ensemble | SigLIP | named | DINO C2ST |
|---|---|---|---|---|
| deploy, no guidance | 0.623 | 0.768 | 0.860 | 0.965 [0.944, 0.981] |
| step 0.03 | -0.026 [-0.067, +0.010] | **-0.017 [-0.032, -0.004]** | +0.013 [-0.006, +0.032] | 0.962 [0.939, 0.980] |
| step 0.1 | -0.024 [-0.071, +0.019] | +0.025 [-0.005, +0.057] | **+0.037 [+0.012, +0.063]** | **0.993 [0.986, 0.998]** |

At 0.03 the head moves SigLIP by a third of the 0.05 yardstick and DINO not at all. The head's own logit on the
bench draws went from -0.34 to -0.24 only: most of each push is undone by the palette and grid snap after it. At 0.1
the push survives the snap and makes the drawings *more* fake to every critic: DINO separates them almost perfectly,
and prompt naming falls. The head's direction is a feature of how deploy draws, not of what makes a real
scene, so following it harder draws an adversarial texture. Step 0.3 was stopped unread. This closes draw-time
critic gradients on this head, the third family after capacity and data to sit inside the noise band; the 0.05
bar is not reachable on the head's gradient.

## A VLM draws by hand against the critics: does not converge (2026-10-30)

The owner's "stupid but interesting" test (`probes/vlm_draw.py`): qwen3-vl picks a palette and lays a 48x48 canvas
out as painted shapes (structured output), then each turn sees the image, the grid as text and the critics' read
(SigLIP real head P(real), the taste model's 1-5 score, colours used, orphan pixels, dither) and answers with palette
changes, shapes, row rewrites and single-pixel edits, until P(real) >= 0.5 and taste >= 4. Palette and grid are
exact by construction. One call a pixel would be 2,304 calls before any revision, so a turn carries a list of edits.

* **qwen3-vl-4b at temperature 0 cannot write a raster blind**: asked for the rows, it wrote one colour sixteen times
  and 2,304 zeros; asked for shapes, it repeated one rect until max_tokens. Shapes first, then edits, on the 8B at
  temperature 0.7 is the version that draws at all.
* **On the 8B, nine turns (prompt "a small cottage by a river under a sunset sky")**: taste 1.12 -> 1.00-1.36, P(real)
  0.23-0.38, with no trend in either. The drawing is three flat outlined bars, with nothing a person would call a
  cottage. The critique repeats itself turn after turn ("too many orphan pixels"), and the turn that cleared the
  orphans (11 -> 0) did it by painting over the cottage. The run then died on an answer truncated mid-JSON (now
  skipped as a lost turn). At about 2 min a turn, this is spatial placement the model does not have.
* **The SigLIP head is meaningless this far from its training pair**: it gives these flat blocks P(real) 0.33-0.38,
  what it gives deploy's draws (0.375). Taste is the critic that tracks quality here, and it never left 1.

So a VLM can plan (entry 178's layout is the useful half of this idea) but cannot paint. Not booked further.

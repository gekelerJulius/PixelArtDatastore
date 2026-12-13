# The gap, audited: what a better plan, a tuned A and more capacity can buy (2026-12-06)

[index](../idea-survey.md) · previous: [hypotheses and tests](08-hypotheses-and-tests.md)

Read before choosing the next card job on A, or before proposing a plan-side, capacity or RL fix for A. It records
an outside review of the record, made with no card. It has three parts:

* two research rounds by a local model (Qwen4-35B-A3B on Strata, with the whole generation record in its 1M-token
  context, read-only);
* a check of each claim against the repo;
* one CPU measurement.

It closes with the plan the owner approved. Nothing in it is a card result.

## What the two rounds proposed, and how they held up

Round 1 ranked eight plans and one moonshot. Six plans and the moonshot were this survey's own items, often in its
words:

| round-1 plan | survey item |
|---|---|
| GRPO on hold1 | I14 |
| autoguidance + plan CFG | I9, I10 |
| arl2 | I1 |
| kNN-LM / Efros-Leung | M3, T9 |
| DDO on the AR | I8 |
| CoopNets | M5 |
| moonshot: a next-scale model | I22, [todo/203](../../../todo/203-one-net-two-scales.md) |

Round 1 did not apply [part 8](08-hypotheses-and-tests.md)'s results, which had already ruled on several of these.
The two new plans were a contour channel in the plan and an object-level plan.

Round 2 answered seven questions from the owner and the review. Its moonshot was one raster AR over the whole window
at pixel resolution, with the plan as cross-attention. That is the raster-head line of
[parts 02-08](../palette-index/coarse-to-fine/8-any-vs-raster.md) (64 px stage DINO FD32 14-27; flatness is
exposure, learnings 26, 28, 30). That line was left for edge-then-colour because the split made learning about 4x
cheaper ([part 11](../palette-index/coarse-to-fine/8-any-vs-raster/11-stall-diagnosis.md)). A new moonshot is still
open. The full text of both rounds and both reviews is outside the repo, in `~/llm/pixelart-research/`.

### Verdicts

| idea | verdict | the evidence |
|---|---|---|
| GRPO on hold1 (I14) | valid; incremental | Never run: `scratchpad/queue_i14.sh` was queued for 2026-11-30 and there is no `grpo1`. Its ceiling is about what best-of-8 shows inside A's own distribution (pick7: -0.83 DINO). Part 8's H3 says on-policy RL alone cannot reach the reals. |
| GRPO's budget | **the recipe's estimate holds; todo/206's figure does not** | `edgecol_grpo.toml` says a 64-draw update takes about a minute (~300 updates a night). [todo/206](../../../todo/206-a-fewer-steps-self-distilled.md) states 418 s per 32 windows at 512 steps, which would make an update ~14 min, and both rounds and this review first took that at face value. But hold1's 8-seed read (`scratchpad/hold1/read_last8`, 2026-11-26) wrote one 256-window seed every ~4.5 min at 512 steps, with B and the judges included. So 64 draws take ~1.1 min, and 206's number belongs to some other setup. |
| autoguidance, plan CFG (I9, I10) | small side-bet | The survey's own odds are 25% for -0.2 to -0.5 DINO. Plan CFG needs `plan_drop` in hold1's training: it was 0.1, so it is usable. |
| arl2 (I1) | blocked on the owner | The arl2 gate ran. The "contradiction count" both rounds proposed as a gate is T2's bad-cut count, and an exact union-find mask makes it 0 by construction, so it cannot be a gate. The AR is ~10 DINO behind hold1 (15.6 / 10.7 against 5.8). |
| arl2's gain bound | worth one read before any build | Repair the bad cuts on arl1's saved draws by merging, then read through B. This needs the card (B and the judges), not only the CPU, as round 2 claimed. |
| contour channel in the plan | **capped; parked** | See the measurement below, and the plan-side ceiling. |
| object-level plan | **capped; parked** | A bounding box carries less layout than T3's blurred real. The labels are not ready: `obj:pieces` 78/100 against a bar of 88, and the object tree's parent head 0.572 against 0.80 ([todo/118](../../../todo/118-objects-the-top-level-from.md), [todo/127](../../../todo/127-object-tree-eomt-dinov3.md)). |
| Efros-Leung, kNN-LM (T9, M3) | a valid test, capped | T6: 11.8% of real 4x4 cells (59% of six-part cells) have a motif never seen in 9.2M, so pure lookup needs a back-off path. |
| DDO on the AR, CoopNets (I8, M5) | conditional or weakened | DDO only once the AR is within ~1.5 DINO of hold1. M5 runs against part 8's H3 floor. |
| next-scale model; whole-window pixel AR | not new | Both repeat a family that failed: the coarse handoff, and the raster head. |

### Corrections the review made to the rounds' reading of the record

* **Units.** 3.55-4.01 is the floor for *new* scenes only. Draws on the real plan redraw the bench's own scenes, so
  their floor is near 0 ([part 16](../palette-index/coarse-to-fine/8-any-vs-raster/16-region-b-and-dither.md)).
  So "A's links cost 3.8" is in real-plan units, and the deploy gap is a different number.
* **Selection is not additive.** The DINO-nearest oracle pick (5.51 to 4.31, part 28) and pick7 (5.76 to 4.93) are
  both choices among the same 8 draws. The oracle reads the real in DINO's own space, and its pixel AUC got worse
  (0.589 to 0.617).
* **Stale evidence.** The structure gap ("stroke 0.048 against 0.276") was read on G10j
  ([3-restart-to-g10k](../palette-index/coarse-to-fine/3-restart-to-g10k.md)), two generations before hold1. It
  has not been read on hold1.

## The gap, accounted

| | number | source |
|---|---|---|
| deploy chain on the prior's inputs | DINO 6.40 against 3.55-4.01 for new scenes: **about 2.4-2.85 over the floor**; pixel AUC 0.589 (chance 0.5) | part 30, part 16 |
| the prior's share | about 0.6 DINO (plan alone 6.26, palette alone 6.25) | part 30 |
| B's share | small. B on the real links reads pixel AUC 0.538 and struct 0.493, about the floor | part 8, T3 table |
| A's share | the rest, and nearly all of the pixel tell | |
| what layout knowledge can buy | **about 1-1.3 DINO at most, and nothing on the pixel critic**: T3's blurred-real oracle, sigma 1 to 0.5 | part 8, learning 67 |
| what selection among A's draws buys | about 0.8 DINO, and it moves the pixel critic (0.623 to 0.544) | pick7 |
| what remains | at least ~1.5-2.5 DINO and the pixel tell: how A draws boundaries and single pixels | |

**What A gets wrong**, from part 8 and parts 19 and 23:

* A hedges inside regions: on real context its entropy is ~3x its NLL there (T1, measured on arl1), so stray cuts
  close into specks where the real is flat.
* It is overconfident on boundaries, which come out *more* regular than real ones (T5).
* It draws too few regions where the real holds detail (69 against 103 on the flagged draws).

So it puts detail where noise would go, not where an artist would: regression to the mean level of detail
(learning 33). A plan cannot carry that, because it lives below the plan's 4 px scale.

## Measurement: would the prior be able to draw a contour plan? (CPU, 2026-12-06)

Script: [`probes/palette/contour_info.py`](../../../probes/palette/contour_info.py). It runs on the 943 held-out s64b
windows, about 163k inside 4x4 cells. Each cell gets a contour class: its boundary share in 4 bins, times whether it
holds a 1-px stroke pixel (a pixel that differs from both neighbours on an axis). The script reads how much of that
class today's DINO plan code predicts, as held-out cross-entropy (fit on half the windows, read on the other half):

| | bits a cell | bits a window |
|---|---|---|
| H(c) | 2.339 | 404 |
| H(c given the code) | 2.118 | 365 |
| H(c given the code and its 4 neighbours) | 2.104 | 363 |

**The plan explains about 10% of the contour class.** A contour channel is therefore mostly new information.

* For A, that is help, but T3's sigma-0.5 guide already carries much of it, and it bought at most ~1.3 DINO and
  none of the pixel tell.
* For the prior, it is about 363 more bits a window to draw: 1.3x its whole current plan (280 bits). The prior
  cannot yet draw today's plan indistinguishably (arp3c's plan c2st 0.58-0.61), and better plan statistics have not
  made better images (learning 53).

The plan-side line (contour, objects) is parked. Its ceiling is low, and its prior cost is high.

## Capacity: rule it in or out cheaply

The record does not show that the remaining error needs a new representation. That is what is left once the plan
oracle and the sampler fixes have failed. A model too small to hold sharp local conditionals would show the same
signs, so capacity is a suspect to rule out. Two reads already lean against it:

* wide1 (d 384 to 768) tied. But it was a function-preserving widen with a 73-min fine-tune
  ([part 23](../palette-index/coarse-to-fine/8-any-vs-raster/23-width-and-revision.md)), not a larger model
  trained from scratch.
* G9-big gained 3% nats and no DINO ([1-g6-to-g9](../palette-index/coarse-to-fine/1-g6-to-g9.md)). That was an
  older model.

**The owner's design: shrink first.** Quality usually grows with the log of model size and flattens out. Train an
A at about 1/16 of hold1's parameters, from scratch, on hold1's recipe, and read it at the same train-minutes on the
chain.

* If it reads near hold1, the curve is flat where A sits, and capacity is ruled out at low cost.
* If it is far worse, a quarter-size and then a larger A are worth their card time.

## The hole test: does A's local drawing fail, or does its whole draw drift?

Every fix so far guessed at a cause. The [link
ladder](../palette-index/coarse-to-fine/8-any-vs-raster/17-the-link-ladder.md)
keeps a *random* share of the real links, and that never isolates local skill from whole-window drift.

**The test.** Keep a real window's links everywhere except one square hole (4, 8, 16 or 32 px), placed on boundaries.
A redraws only the hole, B colours the result, and the hole is judged against the real window.

* **A small hole already fails.** A's local conditionals are wrong even with perfect surroundings. That is the model
  or the representation, and no sampler, plan or RL polish reaches it. Change the representation where the error
  is. A candidate is I6: a global model over 4x4 cells for layout, plus an exact small AR inside each cell. T6
  says real cells are well covered and the draws sit on that support, so a per-cell draw is learnable.
* **Small holes pass and only big ones fail.** A's local conditionals are fine and the draw compounds. Then
  training on A's own draws (I14) is the principled fix.
* **The hole test on the tiny A as well** answers the capacity question for this very error, not only on the
  chain's score.

### Results (2026-12-06, [todo/211](../../../todo/211-tiny-a-and-the-hole-test.md))

On the non-deploy B (`bmshare1/best.pt`), where hold1 reads 6.79 DINO and pixel 0.738:

* **The tiny A** (0.94M parameters) reads 15.96 DINO, 9.2 worse. Capacity matters below hold1.
* **The hole test.** hold1's 4-16 px holes are at the floor, and 32 px is caught at C2ST 0.521, under-cut (cut 0.329
  against 0.360). The tiny A is caught from 8 px and reaches 0.596 at 32 px, under-cut the same way (0.242). So
  hold1's local conditionals are fine, and its error is the layout it settles on across a hole's own draw.
* **The branch.** This is the compounding case. Training on A's own draws (I14) has failed every time, so the next
  step is a trained layout choice: a whole-window seed
  ([todo/212](../../../todo/212-a-whole-window-seed.md)). A quarter-size A then says whether the capacity curve is
  still steep at hold1.

## The plan (owner, 2026-12-06)

1. A tiny A (~1/16 of hold1's parameters), from scratch on hold1's recipe, read on the deploy eval (8 seeds,
   bmshare1, revise 0.3) against hold1. hold1's lineage changed recipe along the way, so equal train-minutes are not a
   clean comparison. [todo/211](../../../todo/211-tiny-a-and-the-hole-test.md) has the run.
2. The hole test, built while it trains, then run on hold1 and on the tiny A.
3. Then one branch:
   * local failure with no capacity effect: a per-cell representation (I6);
   * compounding: I14, whose code and recipe are ready;
   * a steep capacity effect: a larger A.
4. Parked:
   * the contour and object plans, autoguidance, DDO on the AR, CoopNets;
   * both round moonshots;
   * arl2, until the AR line is back in play.

   Best-of-8 at deploy stays the owner's call (8x draw time for -0.83 DINO).

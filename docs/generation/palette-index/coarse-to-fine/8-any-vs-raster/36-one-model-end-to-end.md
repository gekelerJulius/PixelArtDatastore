# One model, end to end: the design (2026-12-10)

previous: [caption guidance on the scene prior](35-caption-guidance-on-the-prior.md) ·
[index](../8-any-vs-raster.md)

Read this before you start work on the single model, or before you spend card time on training the chain's stages.
The owner decided on 2026-12-10 to replace the three-model chain (scene prior, A, B) with one model that reads the
caption and draws the palette-index window. Nothing here is measured yet; the gates below say what decides it. The
work is [todo/219](../../../../../todo/219-one-model-end-to-end.md).

## Why

The owner's case: a chain of separately trained models is a temporary win at best. Each stage trains on real
inputs and is then fed another stage's guesses, the stages cannot be trained against each other cleanly, and every
knob has to be tuned against the others. The record of the last two weeks agrees: most of the gains and losses were
hand-offs.

- The prior's plan and palette cost A + B 1.6 DINO at deploy (chain4, part 34).
- B reads colour shares that no stage draws at deploy, so it gets an even stand-in (part 34).
- A never sees the caption and loses 26 points of caption top5 on real inputs (part 35, rule 78).
- Handing the prior's states to A lost +0.42 DINO ([todo/209](../../../../../todo/209-a-and-prior-together.md));
  A cannot see colour while it draws shape ([todo/217](../../../../../todo/217-colour-aware-a.md)).
- RL on whole draws (GRPO, todo/214) could only ever reach one stage.

What argues for care, not against: part 11 trained one masked model on the pixels (mdm3, real plan and palette
given), and A + B matched its 600-minute FD at 150 minutes, so the split made learning about 4x cheaper. mdm3 was
still gaining 1-2 FD an hour when it stopped, on a tenth of today's data and before links as a target, revise,
guidance or any of parts 12-35's samplers. The single-model failure in the record is the raster head at pixels
(flat draws from exposure, rules 26, 28, 30), which this design does not use.

## The design

**Data.** The gated lossless scenes: 1.95M, against the 146k the scene prior trains on
([todo/199](../../../../../todo/199-scene-data-13x.md)). A and B train on s64b's 2.6M rows, but those are 94k scenes,
0.5M whole sprites and 2.0M crops of images with a short side under 128, so the scenes are new to them too. Taste
becomes a condition, not a cut, and uncaptioned scenes train through the caption-dropped path. Many 64 x 64 windows a
scene, stored as s64b stores them now: the palette (exact colours), the palette-index map, the 16 x 16 DINO plan codes,
the SigLIP2 caption vector and nouns, size and taste. Augmentation: flips and a shuffled slot order (the pointer head
below makes slot order meaningless).

**Tokens**, one sequence, every group maskable:

| group | count | vocabulary | today's model |
|---|---|---|---|
| palette slots | 64 | NK 1024 Oklab colour codes, or unused | the prior's palette |
| plan cells | 16 x 16 | 1024 DINO k-means codes | the prior's plan |
| pixels | 64 x 64 | a pointer to a palette slot | A's links and B's colours |

Conditions, each dropped about 10% of the time so guidance comes free: the caption (pooled vector plus nouns),
size and taste. The plan is also dropped as a group, so plan guidance (todo/218, worth -0.50 DINO on A) comes free.

**Architecture.** An hourglass transformer, about 100-200M parameters:

- 64 x 64 pixel tokens with local (windowed) attention;
- down to 32 x 32, then 16 x 16 with global attention, where the plan cells, the palette slots and cross-attention
  to the caption live;
- back up to the pixels with skips.

A pixel's output is a pointer: its state scored against the 64 palette-slot embeddings, as B picks a colour
today. That is lossless, fits any palette size, and needs no snap or finish. The 16 x 16 level does the prior's
job and the 64 x 64 level does A's and B's, in one net trained on one loss.

**Loss.** Masked-token cross-entropy over every group (masked discrete diffusion), a weight per group, and a mask
rate drawn per group. Most samples reveal palette and plan before pixels, so training covers the order the sampler
draws in (rule 76); the rest are uniform, so any order stays in reach. Auxiliary heads:

- A's links (8-neighbour same-colour) as BCE on the pixel level, the target that made the split 4x cheaper to
  learn (part 11), now a second loss on one net instead of a second net;
- the DINO plan codes predicted from the 16 x 16 level even when they are given or dropped (a REPA-like semantic
  target).

**Sampler.** Iterative unmasking, palette and plan first, pixels after, with every lever the chain found:
revise in place (rule 49), a temperature per group (cool colours, keep cuts at 1: rules 14, 74), caption guidance
near 2 (rule 77), plan guidance near 1.5 (todo/218). A stage diagnostic is a clamp: pin the palette and plan to the
real ones and the pixel draw is today's "A + B on real inputs" read.

**Compute.** bf16, the 30-minute checkpoint clock, resume from `last.pt` as data grows. Throughput is measured in
the first hour on the 4070 before any run length is promised; activations at 4,096 pixel tokens bind, not weights.

## What carries over

| from the chain | into the one model |
|---|---|
| palette-index tokens, exact palette (rule 66) | the representation, unchanged |
| A's links (part 11) | an auxiliary head |
| the prior: palette before plan (arp3) | the default unmask order, trained (rule 76) |
| revise, cool B's colours (rules 49, 74) | per-group revise and temperature |
| caption guidance 2, plan guidance 1.5 (rule 77, todo/218) | caption and plan dropout, guidance at draw |
| masked any-order, not raster (rules 26, 28, 30) | the whole design |
| chain_paired, subject_match, the judges, zoom sheets | the yardsticks, unchanged |
| judge the deploy draw on several seeds (rules 35, 52, 72) | the gates read the caption-only draw |

## Gates

| gate | what | passes if | cost |
|---|---|---|---|
| G0 | the window set from 1.95M scenes; the reals round-tripped through the tokens (rule 66) | exact copies | CPU, a few card-hours for DINO codes and SigLIP text |
| G1 | a small model (~40M) on s64b's 146k, palette and plan clamped to the real | at equal train time at least mdm3's curve; heading for A + B's 3.72 DINO and 64% caption top5 | ~6 card-hours |
| G2 | the full model on the new set, caption only | under the deploy chain's 5.56 DINO with caption top5 over 56% | a multi-day run |
| G3 | on-policy fine-tuning of the one model (identity and realism rewards, eval.guarded) | holds on 8 seeds against the other critics | after G2 |

The chain stays the baseline and the fallback until G2 passes. Its remaining card time is sampler reads
(todo/208, 218), which also set the one model's sampler; no further stage training.

## Started (2026-12-10)

The owner said start now. The chain's queue was cut to what is fast or carries to the one model:

- kept: plan guidance 2 for the first 30% of steps (the guidance interval), a best-of-8 pick by caption score
  (does reranking carry identity), min-p after caption guidance 3 (does truncation let guidance go higher), plan
  guidance 1.5 on the deploy chain's own plan (guidance on a generated plan, the one model's own case);
- cut: the finer plan-guidance weights (1.25, 1.75, 2.5, 3), B's even shares, min-p at 2, and all stage training
  (A reads the caption, GRPO on A).

G1's code is `pad/gen/one.py` with `pad/gen/recipes/one_g1.toml`: 41.9M parameters, the 32 x 32 level holding
1,024 patch tokens, the 64 slots, the caption and the place in one global attention. On a shared card with gradient
checkpointing, a smoke run took 1.2 steps a second at batch 32; the alone rate is the first thing G1 reports. G0's
builder (`probes/palette/one_data.py`) waits on the store's database, down since the 12-06 reboot.

## Risks

- **The tuned chain leads for days.** It has two weeks of sampler work behind it. G1 is the cheap check that the
  one model learns at a usable rate; G2 is read on the curve, not one endpoint (rule 35).
- **Global coherence at 64 x 64 from local attention.** The 16 x 16 global level is the guard; the hole test
  (todo/211) reads whether a draw drifts over half a window.
- **The plan codes as a group may be the wrong coarse level**
  ([todo/215](../../../../../todo/215-a-coarse-code-that-commits.md)). They stay because they are what the prior
  learned well; dropping them is a later ablation.

next: [the basics, from deploy back](37-the-basics-task-data-model-loss.md), which revises the data, tokens and
loss above.

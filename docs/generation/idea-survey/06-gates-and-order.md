# Gates and order: what to run first, and the ranked table

[index](../idea-survey.md) · previous: [new representations](05-new-representations.md) · next:
[moonshots](07-moonshots.md)

Nothing below has run. The card stays with Strata, and arl1b is paused at 249 train-min until the owner says
otherwise.

## Step 0: the reads that cost no training (about an hour of card and CPU in total)

| # | read | where | decides |
|---|---|---|---|
| G1 | share of arl1's drawn tokens that break the local partition rule, and the cuts inside joined components (real 0) | CPU, saved draws | whether I1 is the fix for arl's fragmentation |
| G2 | arl1b with bmshare1 instead of coolb1, 4 seeds | card, about 10 min | how much of arl's gap is over-splitting (I2) |
| G3 | arl1's per-token NLL on hold1's draws against held reals: AUC, rank correlation with the RGB critic, NLL pick on pick7's saved pools | card, minutes | whether the AR is a judge or teacher (I11, I13, I18) |
| G4 | arl1 with min-p 0.02, 0.05 and 0.1 at T 1 | card, about 10 min | whether arl's noise is tail tokens (I3) |
| G5 | hold1 with autoguidance by a weaker A, and plan CFG, early-only | card, about 1 h | I9 and I10. First check that a weaker A with hold1's inputs exists (an early or pre-cooldown checkpoint) |
| G6 | the share of 3x3 and 4x4 partition patterns off the real support, for hold1, arl1 and held reals | CPU | I23 |
| G7 | hold1's calibration on raster-prefix masks | CPU, held batches | whether hold1 can teach the AR (I18) |

Of these, G1, G3 and G6 inform more than one idea.

## Then, by branch

* **G1 high (above about 2%):** I1 (arl2) first, then I4 on top of it. If arl2 reaches within about 3 DINO of
  hold1, go to I16 (DPO, half a day), then I15 (SCST or GRPO), and I8 (DDO) once within 1.5.
* **G1 near 0, G2 or G4 large:** arl's error is over-splitting or tail noise. Keep the AR line, with I3 or the
  merging B in its evals, and go to I4.
* **G3 AUC above 0.8:** the AR is a usable energy whatever its own draws are worth. It feeds I18 (distillation into
  the AR's draw), I13's acceptance, and I14's reward as a second judge beside the RGB critic.
* **The AR line stalls** (arl2 + I4 above 10 DINO): put the AR down. I14 (GRPO on hold1) becomes the main
  training route, and I6 or I19 become the architecture bet.
* **G5 pays:** keep it in the deploy draw as a knob. It stacks with everything else here and needs no training.

## The ranked table

Ranked by value per hour. "Gain" is the target on the chain's paired DINO, and the odds are guesses.

| rank | idea | part | kind | cost | gain if it works | odds |
|---|---|---|---|---|---|---|
| 1 | G1-G4 free reads on arl1 | [2](02-the-ar-a.md) | read | 1 h | decides the AR line | n/a |
| 2 | I9 autoguidance on hold1, early-only (+ I10 plan CFG) | [3](03-the-masked-a.md) | draw, no training | 2 h | -0.2 to -0.5 | 25% |
| 3 | I1 valid-partition AR (arl2) | [2](02-the-ar-a.md) | output space | 1 h code + 4 h | arl 15.6 to under 10 | 40% |
| 4 | I11 the AR's NLL as a judge of hold1 | [3](03-the-masked-a.md) | read | 1 h | unlocks I13, I18 | 35% |
| 5 | I14 GRPO on hold1's own trajectories | [4](04-training-on-whole-draws.md) | whole-draw RL | 1 day + 2-4 h | -0.3 to -1.0 | 30% |
| 6 | I4 bitwise self-correction on the AR | [2](02-the-ar-a.md) | training data | 2 h + 1 h | -2 to -4 on arl | 25% |
| 7 | I3 min-p on the AR | [2](02-the-ar-a.md) | draw | 30 min | -2 on arl | 30% |
| 8 | I16 DPO on the AR from ranked pools | [4](04-training-on-whole-draws.md) | preference | half a day | -0.5 to -1 on arl | 25% |
| 9 | I15 SCST or GRPO on the AR | [4](04-training-on-whole-draws.md) | whole-draw RL | 1 day | -1 or more on arl | 35% |
| 10 | I8 DDO on the AR (exact ratio) | [2](02-the-ar-a.md) | adversarial | 30 min + 30 min | -0.3 | 40% once near |
| 11 | I5 a causal critic's tilt, then distilled | [2](02-the-ar-a.md) | draw, then training | 1 day | -1 to -3 on arl | 35% / 17% |
| 12 | I23 pattern-support gate | [5](05-new-representations.md) | read | 1 h CPU | decides motif tokens | 20% |
| 13 | I7 draft-conditioned AR | [2](02-the-ar-a.md) | new stage | 1 day + 4 h | under hold1 | 20% |
| 14 | I6 next-cell AR (global and local) | [2](02-the-ar-a.md) | architecture | 1-2 days | under hold1 | 25% |
| 15 | I18 GKD from hold1 into the AR | [4](04-training-on-whole-draws.md) | distillation | 1 day | toward hold1 | 20% |
| 16 | I17 RTB on the AR | [4](04-training-on-whole-draws.md) | tilted fine-tune | 1 day | as I15, keeps variety | as I15 |
| 17 | I12 twisted SMC on the soft map | [3](03-the-masked-a.md) | draw time, owner | 1 day | -0.4 at 4x draw | 30% |
| 18 | I19 strokes on the crack lattice | [5](05-new-representations.md) | architecture | 1-2 weeks | unknown | 15% |
| 19 | I20 merge-split process | [5](05-new-representations.md) | architecture | 2 weeks | unknown | 15% |
| 20 | I21 analog-bit region map with DUO | [5](05-new-representations.md) | architecture | 1-2 weeks | unknown | 15% |
| 21 | I22 next-scale A | [5](05-new-representations.md) | architecture | 1 week | unknown | 15% |
| 22 | I24 retrieval reference | [5](05-new-representations.md) | conditioning | 1 day | unknown | 15% |
| 23 | I13 Swendsen-Wang region moves | [3](03-the-masked-a.md) | draw time, diagnostic | 1 day | ceiling of region moves | 20% |

## Sources not cited in the parts

* PixelBench ([2611.02540](https://arxiv.org/abs/2611.02540) and [2611.20628](https://arxiv.org/abs/2611.20628),
  two separate papers with one name) has LLMs write a palette followed by an index grid. That is this chain's
  palette-first order, but there is no method to take. Speed-RL ([2512.01094](https://arxiv.org/abs/2512.01094)) is
  RL for faster masked draws, not better ones.
* The SMC line has more: a learned twist for discrete diffusion ([2605.23346](https://arxiv.org/abs/2605.23346))
  and nested SMC ([2608.20123](https://arxiv.org/abs/2608.20123)). They are relevant only if I12 is taken up.
* The claims above come from abstracts and search summaries. The papers' full tables were not read. Before building
  an idea, read its paper and add it to [the ledger](../../../papers/ledger.md).

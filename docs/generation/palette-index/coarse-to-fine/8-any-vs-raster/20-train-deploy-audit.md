# Where each model is used off the task it was trained on

The owner asked, after A's self-conditioning finding in [part 19](19-prior-palette-plan-cooling-and-a-s-regions.md),
for a pass over every model in the chain. Each one was compared between its training loss and its deploy sampler, to
find other places where a model is not trained on the exact task and inputs it gets at deploy (2026-11-21). The chain
is the scene prior (caption to palette and plan), then A (links), then region B (colours). The code read:

- `probes/palette/scene_prior.py`, `scene_read.py`, `cold_start.py` (the prior).
- `links_mdm3.py`, `links_mdm6.py`, `links_reg.py`, `link_ladder.py` (A).
- `b_region.py`, `mdm.py` (B).

The two new tells were measured with `probes/palette/deploy_gap_read.py`.

## Two tells no critic was pointed at

- **Every chain colour sits on the prior's codebook.** The prior draws palette slots as codes of a 1024-entry Oklab
  k-means, and `scene_read.py` paints the centroids. Each image's mean Oklab distance from its colours to the nearest
  code reads 0.0008 drawn (8-bit rounding) against 0.0115 real. That one number tells the two apart at **AUC 0.996**
  (two seeds, `scratchpad/planread` coldPc8). The control is sched3's draws, which use the real palettes: 0.499.
  - The palette read in part 19 was null because it compared codes with codes, so it was blind to this.
  - B is trained on exact real colours and is given centroids at deploy.
- **The codebook merges real colours.** 39% of real palettes (20,000 s64b windows) have two used colours on one code,
  about 2.0 of 19.6 a window. The prior is trained on those code palettes and draws them, and the chain paints both
  slots one colour. That costs about two colours a window, which is where the chain's colour-count gap
  (-0.31 to -0.40 IQR, part 16) may come from. It also merges regions (next item).
- **B merges regions that A cut.** The final image has one colour across a link A drew as a cut. Real images do this
  on 0.02% of their cuts (rounding). B does it on:
  - **1.5%** of A's cuts with real palettes (sched3 sq, seed 0);
  - **4.0 / 4.2%** in the chain (seeds 0 / 100).

  The chain's extra 2.5 points fit the duplicate codes. The 1.5% has two candidate causes:
  - B commits about 9 of a window's ~149 regions per step (16 steps), each drawn alone, so two touching regions drawn
    in one step can pick one colour. B's own rule, that a known touching region's colour is never offered, cannot
    reach them.
  - A forced pick when every allowed colour is forbidden.

  No eval reads A's structure through B, so this has been invisible. A's joins are never split (0.0000), because of
  region fill.

## Every mismatch found, ranked by expected quality cost

| # | model | train | deploy | status |
|---|---|---|---|---|
| 1 | prior → B | exact real palette colours | codebook centroids: on-codebook tell, duplicates | cell colours remove the tell (gap1); exact head in colour1 |
| 2 | B | regions on real links; touching regions differ | A's links; same-step neighbours drawn blind (16 steps) | steps do not fix it (1.0% at 256); forbid read in soft2 |
| 3 | A | soft map from one soft-free pass at the same mask | soft map carried through 512 steps | measured: [part 21](21-a-s-carried-soft-map.md) |
| 4 | A | soft is 0 on every known link | links committed last step keep their soft value | found here; free fix |
| 5 | A, B | real plans, counts, links (teacher forcing) | upstream draws | known: interface tune, drawn context |
| 6 | prior | caption parts kept at random (all kept ~5%) | the full caption | low: follow gain equal on real captions |
| 7 | A | real count | drawn used-slot count, duplicates included | small; fixed with 1 |

- **4, stale soft on committed links.** At deploy, the soft map is computed from each step's mask and then used
  after that step's commits. The links just committed are therefore known but still carry their pre-commit
  probability. In training, soft × known is always 0. This touches about 1/512 of the links per pass (up to 2/512
  late under sq). The sampler fix is to multiply soft by (1 − known) at use time. The SOFT=fresh arm already does
  this. The training fix for 3 has to match whichever sampler ships.
- **Ruled out.**
  - The prior's parallel draws: 32 to 512 steps tie on every metric (part 18).
  - A's same-step commits (part 15).
  - The hide-rate weighting: RP=3 for A and RP=2 for B both lean to high hide, as the sq and linear schedules spend
    their passes. Training masks are iid, and the deploy known set is a uniform random subset of the same size.
  - Caption-tag leakage: rc_gain and gain both read 3.11 cell nats.
- **Cold starts and plan guidance** (COLD_A, COLD_P, PCFG) draw off the model's own distribution on purpose. They are
  symptoms to retire once 1 to 5 are fixed, not train/deploy bugs.

## Fixes and what runs

- **1, colours.** The zero-train read is `COLOUR=cell` in `scene_read.py`: each used slot takes a random real s64b
  colour from its code's cell, so the on-code tell and the duplicates go. The full fix is an exact-colour head on the
  prior, which predicts each used slot's 8-bit RGB given its code. It needs a heads-up first.
- **2, B's steps.** `probes/palette/fixed_links_read.py` reruns B at 16, 64 and 256 steps on sched3's fixed links.
  At 256 steps there is at most one region per step, so no same-step merges remain: the 256-step residual is forced
  picks.
  - If the merges go and the image metrics gain, the choice is between more steps (cost about half of A's draw at
    256) and extending B's rule to same-step neighbours. That extension is B's definition, not a correction.
- **Queue.** `scratchpad/queue_gap1.sh` runs after soft1 (handoff `scratchpad/handoff_gap1.sh`), then B resumes. It
  holds the step arms and the chain at code against cell colours, two seeds, scored by `deploy_gap_read.py`.

## What gap1 measured (2026-11-22)

B's steps on sched3's fixed links (real palettes, seed 0). The merged cuts are the share of A's cuts whose two pixels
end the same colour; real images read 0.0002.

| B steps | DINO FD | CLIP FD | struct AUC | merged cuts |
|---|---|---|---|---|
| 16 | **6.47** | **2.93** | 0.660 | 0.0148 |
| 64 | 6.80 | 3.07 | **0.642** | 0.0118 |
| 256 | 6.63 | 3.12 | 0.649 | 0.0101 |

- **Steps do not fix it.** At 256 steps each region is drawn alone and B still merges 1.0% of the cuts, 50× real.
  Region B has no rule against a neighbour's colour; it learned to avoid one and does so imperfectly. Same-step
  draws are only the third of it that 256 steps removes. FD does not gain from the steps, so B stays at 16.
- **The next read** is `probes/palette/b_forbid_read.py`. It enforces the region map's definition: touching regions
  differ, so a region may not take a committed neighbour's colour, and same-step neighbours that collide are redrawn
  from their own logits. A forced pick stays allowed. It runs at the head of soft2, at 16 and 256 steps. If it gains,
  it ships. If FD worsens, B's merges were hiding A's spurious cuts, which points back to A.

The deploy chain (scene prior, A, B at 16 steps, cold starts) at codebook centroids against each code's real cell
colours. The last column is `code_dist`'s AUC (how far each colour sits from its code; real 0.5 against real).

| colours | seed | DINO FD | CLIP FD | struct AUC | merged cuts | on-codebook AUC |
|---|---|---|---|---|---|---|
| code | 0 | 7.81 | 3.89 | 0.693 | 0.0355 | 0.996 |
| cell | 0 | 7.09 | 3.60 | 0.696 | 0.0123 | 0.522 |
| code | 100 | 6.78 | 3.47 | 0.714 | 0.0362 | 0.996 |
| cell | 100 | 6.95 | 3.56 | 0.699 | 0.0179 | 0.506 |

- **Cell colours remove the codebook tell** (0.996 to 0.51) and the duplicate-code merges (0.036 to 0.015, the
  share fixed links read). FD is a seed-noise tie (mean DINO 7.30 code, 7.02 cell). Cell is the interim until the
  exact-colour head (colour1) is read against it.
- **The chain costs little over real plans and palettes**: DINO 7.0 against 6.5, CLIP 3.6 against 2.9. The struct
  critic reads it more (0.70 against 0.66).

### colour1: the exact-colour head (`probes/palette/scene_colour.py`, 2026-11-22)

A ColourNet, warm-started from the scene prior, draws each used slot's exact Lab colour, one slot a step, R then G then
B, given the codes and the caption. It trained for 60 min (36,396 steps). Held CE at 50% hidden fell from 5.08 at
30 min to 4.95 at 60 min. A colour critic on held palettes reads AUC 0.500, and `code_dist` 0.53. The sheet's drawn
palettes keep real ramps (dark to light runs within a hue), with no off-palette outliers.

| colours | seed | DINO FD | CLIP FD | struct AUC | merged cuts | on-codebook AUC |
|---|---|---|---|---|---|---|
| head | 0 | 7.54 | 3.60 | 0.709 | 0.0156 | 0.558 |
| head | 100 | 6.89 | 3.42 | 0.692 | 0.0187 | 0.541 |

- **The head ties cell colours.** Mean DINO is 7.21 against 7.02, and CLIP 3.51 against 3.58, both inside the seed
  spread (0.65 DINO). The head sits slightly nearer the codes (0.55 against 0.51).
- **The head repeats colours.** 0.9% of drawn colours repeat one already in their palette, against 0.09% real, so the
  window shows a colour fewer. A forbid-repeat mask at draw time would fix it exactly.
- **Cell stays the deploy default.** It needs no training and reads the same. The head remains the base for the
  colour-count and value-range work, because it draws colours given the caption.

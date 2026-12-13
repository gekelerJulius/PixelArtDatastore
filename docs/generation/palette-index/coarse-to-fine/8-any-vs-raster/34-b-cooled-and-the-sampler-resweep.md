# B cooled, merge back on, and the sampler re-swept (2026-12-09)

previous: [On-policy reads and the coarse code](33-on-policy-reads-and-the-coarse-code.md) ·
[index](../8-any-vs-raster.md)

Read this before you change the deploy draw's settings, or judge an A or a B on the chain. One day's sweep of the
sampler on today's chain found the largest single gain of the line, B at temperature 0.3 (DINO 5.68 to 3.87). It
also found that the reads before it ran B with merge off. The follow-ups are in
[todo/216](../../../../../todo/216-b-s-colours-cooled.md).

All reads below: A hold1 best, B bmshare1 best, revise 0.3, the sq schedule, the 256-window bench. "Paired" is
`probes/palette/read_table.py` against the arm named, as d ± se and the seeds it lost on.

## Merge was off in the reads

- bmshare1 was trained and judged with `b.merge=true` (part 30), but `BDraw.merge` defaults to false. The reads
  since then ran it with merge off: rp6, rp6c and rp12, the grpo1 reread, the training evals, hold1/read_last8.
- **With merge on, hold1 reads 5.68 on seeds 100-400; with it off, 6.79 on seeds 100-800.** Comparisons of two As
  under the same B still hold; the absolute numbers are about 1.1 worse than the deploy chain.
- Merge off, seeds 100-800, against hold1 (6.79): rp6 6.73 (a tie), rp12 7.18 (+0.39, worse on 7/8 seeds), rp6c
  (rp6 forked 1 h with a linear LR cooldown) 7.29 (+0.50, worse on 7/8). rp12 is closed and rp6c lost.
- Merge on, seeds 100-400, against the base arm (samp1): rp6 −0.24 ± 0.13 (1/4 worse), rp6c +0.17 ± 0.10 (3/4).
  rp6 under merge is the one A fork still worth an 8-seed read at the new B setting.

## samp1: the sampler knobs on today's chain (merge on, seeds 100-400)

Most knobs were last swept on far older weights (part 13, part 21). Paired against base (5.675):

| Arm | DINO | Paired d | Worse | Note |
|---|---|---|---|---|
| A temp 0.9 | 5.24 | −0.43 ± 0.05 | 0/4 | CLIP better; struct, stroke worse (interior lines joined away) |
| A temp 0.8 | 5.95 | +0.28 ± 0.23 | 3/4 | worse on every judge |
| A sched pow:3 | 5.44 | −0.24 ± 0.07 | 0/4 | |
| revise 0.2, cut revise 0.4 | 5.76 | +0.09 ± 0.16 | 2/4 | |
| B 8 steps | 5.97 | +0.30 ± 0.18 | 3/4 | |
| B 32 steps | 5.64 | −0.04 ± 0.18 | 1/4 | a tie |
| **B temp 0.8** | **4.94** | **−0.74 ± 0.05** | **0/4** | colours only, links unchanged |

## The B temperature curve (btemp1, btemp2, stack1)

| B temp | DINO | Paired d | CLIP | struct | stroke | stat_gap | lone1 | colour AUC | pixel AUC |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 5.68 | – | 2.25 | 0.636 | 0.612 | 0.213 | 0.052 | 0.663 | 0.630 |
| 0.8 | 4.94 | −0.74 | 1.97 | 0.621 | 0.611 | 0.204 | 0.050 | 0.623 | 0.570 |
| 0.7 | 4.56 | −1.12 | 1.82 | 0.612 | 0.610 | 0.198 | 0.048 | 0.604 | 0.595 |
| 0.6 | 4.39 | −1.29 | 1.75 | 0.618 | 0.611 | 0.195 | 0.047 | 0.586 | 0.574 |
| 0.5 | 4.17 | −1.51 | 1.68 | 0.623 | 0.613 | 0.218 | 0.044 | 0.573 | 0.553 |
| **0.3** | **3.87** | **−1.80** | 1.63 | 0.647 | 0.626 | 0.256 | 0.040 | 0.579 | 0.543 |
| 0.05 | 3.82 | −1.85 | 1.59 | 0.683 | 0.653 | 0.308 | 0.036 | 0.611 | 0.603 |

- Every step down is better on 4/4 seeds (se 0.05-0.09) to 0.3, and 0.05 ties 0.3. The links and the region count
  (143) do not move: this is colours alone.
- **Held out (seeds 500-800):** base 5.45, B 0.8 4.73 (−0.72), **B 0.3 3.85 (−1.61 ± 0.07, 4/4)**. The gain holds on
  seeds it was not picked on (rule 62).
- **The other critics have a knee.** struct, stroke and stat_gap are best at 0.6-0.8, colour and pixel AUC at 0.5.
  Below 0.5 they turn worse; at 0.05 struct, stroke and stat_gap are worse than at 1.0. DINO and CLIP keep falling. So
  below about 0.5 the gain is partly bought with colour statistics, which the pixel-level critics see and the
  semantic ones do not. 0.3 is the DINO floor; 0.5 is the point no critic is worse than at 1.0.
- On the sheets, 0.3 reads as the cleanest yet: no stray off-palette region inside a figure, flat backgrounds stay
  flat. Proposed to the owner as the deploy setting (`b.temp=0.3`); undecided.

## A's knobs re-asked on top of B 0.3 (stack1, b03next; seeds 100-400 against B 0.3 alone, 3.874)

| Arm | DINO | Paired d | Worse | Sheet |
|---|---|---|---|---|
| A temp 0.9 + pow:3 (stack03) | 4.39 | +0.51 ± 0.24 | 3/4 | |
| A temp 0.9 | 4.16 | +0.29 ± 0.18 | 3/4 | subjects simplified away |
| A temp 0.95 | 3.89 | +0.02 ± 0.17 | 3/4 | near identical |
| pow:3 | 3.90 | +0.02 ± 0.08 | 2/4 | other layouts, mixed |
| order conf (surest open links first) | 15.86 | +12 | 4/4 | collapse: flat colour fields, subjects gone, 227 regions |
| order conf + linear schedule | 14.88 | +11 | 4/4 | the same collapse, 206 regions |
| order conf:1 (with Gumbel noise) | 5.30 | +1.42 ± 0.08 | 4/4 | no collapse (143 regions); subjects turn into others |
| order lattice (far apart first) | 4.18 | +0.31 ± 0.14 | 4/4 | busier, noisier, 166 regions |
| order center (flood fill outward) | 6.21 | +2.34 ± 0.22 | 4/4 | layouts break up, edges smeared, subjects change |
| A 1024 steps (b03more) | 3.88 | +0.01 ± 0.23 | 3/4 | twice the draw time; struct 0.668, pixel AUC 0.615, 134 regions |
| order raster | 36.15 | +32.3 ± 0.24 | 4/4 | collapse: flat fields with specks, link share 0.915, 85 regions |

- Held out, stack03 (A 0.9 + pow:3 + B 0.3) reads 4.36 against B 0.3 alone's 3.85: +0.51 ± 0.17, worse on 4/4.
  pow:3 alone held out (b03more) reads 4.11: +0.26 ± 0.16, worse on 3/4. Neither joins the deploy draw.
- **The A-side wins at B 1.0 vanish at B 0.3.** A temp 0.9 went from −0.43 to +0.29, pow:3 from −0.24 to +0.02.
  Cooled, A draws more joins (link share 0.745 against 0.726, real 0.722) and the region count does not fall (148
  against 143), so the joins are inside figures: interior lines go, and with them the small parts a noisy B
  coloured wrong. Once B stops painting wrong colours, the lost lines are a pure loss. Those A gains were paying
  for B's error, which is rule 75.
- **Confidence-first is out in every form.** A was trained on random masks; committing its surest links first hands
  it contexts it never saw (all easy joins inside flat areas, no cuts), and it fills the rest as flat fields. Gumbel
  noise brings the region count back but the subjects drift. Raster order collapses worst of all: a masked model
  drawn in raster order sees only the rows above, a context it was never trained on. Random order stays (rule 76).

## pick8: eight cheap drafts do not buy one good one

Best-of-8 at the cost of one draw: 8 drafts of hold1 at 64 A steps, ddo_b2 colours (merge off), the RGB critic
(held AUC 0.974 on its training split) picks one. The bar is pick7's 512-step single draw, DINO 5.76.

- The 64-step single draw (control) reads 12.56; the pick of 8 reads 9.35. The pick buys 3.2, and the short draft
  costs 6.8. Rule 56 again: A's early commits fix the layout (rule 70), and 64 steps commit too much at once.
- Closed. A pick still pays on full draws (todo/210), at full draw cost.

## Why cooling B works so well

`probes/palette/b_temp_calib.py` (bmshare1; part 1 on 256 windows, part 2 on 64, CPU) splits the theories.

| | T 1.0 | 0.8 | 0.5 | 0.3 | 0.1 | real |
|---|---|---|---|---|---|---|
| teacher-forced CE, 30% hidden (nats a region) | 1.377 | **1.359** | 1.469 | 1.881 | 4.651 | |
| the same, 95% hidden | 2.090 | **2.074** | 2.203 | 2.708 | 6.299 | |
| draw on real links: pixel accuracy | 0.580 | 0.599 | 0.622 | 0.626 | 0.630 | |
| share painted in rare colours (under 0.5%) | 0.0202 | 0.0174 | 0.0135 | 0.0123 | 0.0116 | 0.0126 |
| colours a window | 21.69 | 21.31 | 20.53 | 20.02 | 18.73 | 22.59 |

- **Not a too-flat B.** B's likelihood of the true colours is best at T 0.8 at every hidden share, 1% under T 1.0,
  and 0.5 nats a region worse at 0.3. So B is about calibrated, and the gain below 0.8 is a property of the draw.
- **Not same-step clashes.** At T 1.0, 32 steps (half as many regions drawn together) tied 16. At T 0.3 (b03more,
  seeds 100-400 against B 0.3 alone) 32 steps tie (+0.02 ± 0.06) and so do 8 (+0.04 ± 0.09), which cost +0.30 at
  T 1.0: cold draws agree on the likeliest colour, so drawing more regions at once stops costing. Largest regions
  first ties on DINO (+0.07 ± 0.13) and loses colour statistics (stat_gap 0.298 against 0.256). B stays at 16 steps,
  in random order.
- **The tail is error, and B over-spends it.** The allow list hands B the window's palette, shares and region counts,
  and A has fixed the regions, so few colourings are right. A model fitted by likelihood keeps mass on every colour
  that is ever right in a like context. At T 1.0 B paints 2.0% of the pixels in colours that hold under 0.5% of the
  real window, 1.6 times the real 1.26%: one stray colour on a face or in a flat sky, which every judge sees. Cooling
  moves that mass to the likeliest colour; by T 0.5 the rare share is the real one and pixel accuracy is up 0.04.
- **The draw compounds the tail.** B reads its own committed colours: the touching colours, the share spent. A tail
  pick early changes what its neighbours read, a context B never trained on (rule 13). A cold draw keeps the
  context near the real colourings, and the regions of one figure agree on one reading (rule 70's coherence).
- **The knee is lost colours.** Below 0.5 the rare share falls under the real one, and whole palette entries vanish:
  20.0 colours a window at 0.3 and 18.7 at 0.1, against 22.6 real. That is stat_gap's and struct's turn (0.256 at
  0.3 against 0.198 at 0.7). The DINO and CLIP probes judge what the scene shows, not how many colours it uses.
- **Why A cannot be cooled the same way.** A's minority choice, a cut, is the detail; nothing above A supplies it.
  Cooled, A joins more (link share 0.745 at T 0.9 and 0.759 at 0.8, real 0.722) and draws plainer subjects. B's
  minority choice is mostly error, because the palette and the regions are given. Rule 74: cool a stage whose
  inputs settle its answer, never one whose tail is the content.

## Using the mechanism

- **Cut the tail but spend the palette.** On the probe, T 0.3 with the share bias (`b.share=1`) reads pixel accuracy
  0.631 and 21.3 colours a window: the cold draw's accuracy with half of the lost colours back. Min-p 0.4 at T 1.0
  draws like T 0.3 (0.628, 20.2 colours); min-p 0.2 like T 0.8. B revising its colours (`b.revise=0.1`) at T 0.3
  reads 0.631 and 20.3. The b216 queue judges all three on the chain
  ([todo/216](../../../../../todo/216-b-s-colours-cooled.md)).
- **b216 on the chain** (seeds 100-400, paired against B T 0.3 alone, 3.874; struct 0.647, stroke 0.626, stat_gap
  0.256):

  | Arm | DINO | Paired d | Worse | struct | stroke | stat_gap |
  |---|---|---|---|---|---|---|
  | min-p 0.2, T 1.0 | 4.35 | +0.47 ± 0.08 | 4/4 | 0.617 | 0.608 | 0.218 |
  | **min-p 0.4, T 1.0** | 3.89 | +0.02 ± 0.06 | 3/4 | **0.634** | **0.615** | **0.225** |
  | min-p 0.2, T 0.5 | 3.89 | +0.02 ± 0.06 | 2/4 | 0.643 | 0.625 | 0.245 |
  | T 0.3 + share 1 | 4.06 | +0.18 ± 0.03 | 4/4 | 0.630 | 0.610 | 0.180 |
  | T 0.3 + share 2 | 4.27 | +0.40 ± 0.10 | 4/4 | 0.620 | 0.608 | 0.171 |
  | **T 0.3 + B revise 0.1** | **3.72** | **−0.15 ± 0.01** | **0/4** | 0.669 | 0.631 | 0.224 |
  | T 0.3 + B revise 0.3 | 3.73 | −0.15 ± 0.04 | 0/4 | 0.669 | 0.629 | 0.224 |

  - Min-p 0.4 ties T 0.3 on DINO and beats it on every pixel-level critic. It cuts the wrong tail and keeps the close
    calls drawn, as the theory says.
  - B revising its colours wins DINO on 4/4 seeds with a tight se, and costs struct. At T 0.3 a colour's probability
    is near 0 or 1, so the bar hardly matters: the gain is re-reading each region with its surround drawn.
  - The share bias buys the best stat_gap at a DINO cost; 2 is past the point (accents forced into odd places).
- **b216b: B revise held out and stacked** (same pairing; held out against B 0.3 on 500-800, 3.847):

  | Arm | DINO | Paired d | Worse | struct | stroke | stat_gap | dino_probe |
  |---|---|---|---|---|---|---|---|
  | B 0.3 alone | 3.87 | | | 0.647 | 0.626 | 0.256 | 0.844 |
  | **revise 0.1, held out** | **3.70** | **−0.15 ± 0.04** | **0/4** | 0.653 | 0.637 | 0.224 | 0.814 |
  | revise 0.05 | 3.75 | −0.12 ± 0.02 | 0/4 | 0.666 | 0.629 | 0.227 | 0.828 |
  | **revise 0.1 + share 0.5** | 3.78 | −0.09 ± 0.03 | 0/4 | 0.652 | 0.616 | **0.172** | 0.831 |
  | revise 0.1 + share 1 | 3.93 | +0.05 ± 0.09 | 3/4 | 0.646 | 0.610 | 0.157 | 0.833 |

  - B revising holds out. With share 0.5 it gives back 0.06 of the gain for the best stat_gap of any arm and wins
    back most of the struct cost; share 1 scatters accents (the sheet shows lone flecks).
  - b216c, min-p 0.4 at T 1 instead of T 0.3: with revise 0.1 it reads −0.16 ± 0.08 (1/4 worse) and held out
    3.66, −0.19 ± 0.09 (1/4), the same mean as revise at T 0.3 with twice the se, and struct 0.631 against
    0.653. Alone, held out, it ties (+0.03 ± 0.07). The sheets show why: drawn at T 1 inside the band, whole regions
    take the second colour (a dark mirror pane, a white spire). T 0.3 + revise 0.1 stays the deploy candidate.
  - Every arm moves DINO by up to 0.2 and dino_probe by about 0.02: the sampler knobs reshuffle the set, the
    per-window tell stays (next section).
- **Look for other stages whose inputs settle the answer.** A's late commits, once the first ones have fixed the
  layout (rule 70), are near settled by their neighbours: cooling only A's last half may clean specks without the
  joins that cooling all of A costs. The scene prior's palette is not settled by its input and stays warm (rule 54).
- **The split itself is the lever and the limit.** Drawing links first puts nearly all of the uncertainty in A
  and leaves B an easy, near-settled task, which is why cooling B is free. It also means A decides every border
  without the colours that would tell it what a region is. [todo/217](../../../../../todo/217-colour-aware-a.md)
  lets A read B's provisional colours during the draw.

## DINO at the floor, and the draws still look drawn

B 0.3 reads DINO 3.87; three disjoint sets of 256 real windows read 3.55-4.01 against the bench (part 9). The draws
still do not look like the reals, and the two facts agree once you read what the number is:
- **A set statistic of semantics.** dino_fd32 compares the mean and covariance of 256 windows' DINO features in
  their 32 top principal components. It says the set shows the right mix of content, not that each window is drawn
  well. The per-window probes still separate draws from reals: dino_probe 0.825, clip_probe 0.742, struct 0.647,
  stroke 0.626 (0.5 is a perfect generator).
- **Handed over by the bench.** Every chain read gives A the real window's plan (its DINO codes per 4 px cell) and
  B the real palette with its shares and region counts. The semantics DINO grades come in with the plan (rule 4).
- **What the eye sees is relational**: an outline that stays closed and one pixel wide, one light direction, a
  figure that stays one figure. No 32-component summary weighs those.

So DINO no longer ranks this line. The per-window probes and struct and stroke judge it, and a deploy read on the
scene prior's plans and palettes is the honest one.

## Where the per-window tell is (tell1, 2026-12-10)

With DINO at the floor, the per-window probes are the yardstick. Three reads on the deploy chain (B T 0.3, revise
0.1) say where their tell sits and that they under-read it:
- **The eval's probes split a draw from its own real.** `judges.probe_auc` used stratified folds, so a real in the
  training fold teaches "this scene is real" and a draw near it reads low (rule 24 asked for scene folds; c2st had
  them, the probes did not). Paired folds (`clip_probe_g`, `dino_probe_g`, `probes/palette/probe_regroup.py`), seed 100:

  | Read | clip split | clip paired | dino split | dino paired |
  |---|---|---|---|---|
  | B colours the real links | 0.295 | 0.584 | 0.239 | 0.611 |
  | B T 0.3 | 0.778 | 0.828 | 0.855 | 0.891 |
  | B T 0.3 + revise 0.1 | 0.748 | 0.798 | 0.844 | 0.882 |

  The split probes under-read the chain by 0.04-0.05 and invert on near-copies; the deploy chain reads 0.88-0.89.
- **B is nearly solved, given real inputs.** Given the real links (A keeps 99.8%, `a.keep=0.998`), B's colouring
  reads struct 0.571, stroke 0.581, pixel AUC 0.53, stat_gap 0.154, dino_probe 0.61 paired,
  and its sheet looks like the reals.
- **A's shapes carry the tell.** A's region maps alone, each region one random colour (`region_map_probe.py`), read
  dino_probe 0.64-0.70 and clip 0.57-0.68 against a real-vs-real null of 0.47 / 0.41 (0.80 on 2026-11-21's A).
  Random colours hide part of a shape's tell, so this is a floor on A's share.

On real inputs, then, the gains left are in how A draws its shapes (rule 67). The deploy chain adds as much again
from the scene prior (next sections).

## Best-of-8 on the deploy chain (pick9)

`critic_pick.py` on the deploy chain (B T 0.3, merge, revise 0.1, `BT`/`MERGE`/`BREV`), seed 100, 8 draws a window,
the RGB critic fit on 256 training-split windows. Its bench AUC is 0.80 (pick1's on the 5.9 chain: 0.93). Paired
probes from `probe_regroup.py` on the pick's draws:

| Pick | DINO | CLIP | struct | stroke | clip paired | dino paired |
|---|---|---|---|---|---|---|
| draw 0 | 3.52 | 1.74 | 0.653 | 0.607 | 0.807 | 0.863 |
| critic best | 3.68 | 1.64 | 0.631 | 0.628 | 0.803 | 0.871 |
| critic worst | 4.52 | 1.80 | 0.697 | 0.672 | 0.819 | 0.889 |
| DINO-nearest oracle | 2.65 | 1.36 | 0.655 | 0.609 | 0.782 | 0.857 |

Choosing among 8 draws buys no per-window gain: the oracle, picked on DINO, moves the paired probes 0.025 and 0.006.
Every draw of a window carries the same tell, so selection is closed at deploy as well as for training (rule 17:
writing picks back in never held).

## The deploy chain on the prior's inputs (chain4)

Every chain read since 2026-11-27 handed A the real plan and B the real palette with its shares; the last read on the
scene prior's inputs was chain2/3 (2026-11-24, ddo_b2 B: 6.40 against 5.83). chain4 reads the current chain (hold1,
bmshare1 T 0.3, merge, revise 0.1) on arp3c's draws (cells T 0.8), `e2e_read.py --btemp --brevise`, seeds 100-400,
paired against the real-input read (`scratchpad/b216/brev01_b03.log`, probes re-scored paired):

| Inputs | DINO | CLIP | struct | stroke | stat_gap | clip paired | dino paired |
|---|---|---|---|---|---|---|---|
| real plan and palette | 3.72 | 1.62 | 0.669 | 0.631 | 0.224 | 0.784 | 0.877 |
| prior's plan | +1.58 ± 0.17 | +0.53 | +0.007 | +0.029 | +0.148 | +0.037 | +0.028 |
| prior's palette | +0.86 ± 0.21 | +0.55 | +0.051 | +0.006 | +0.084 | +0.049 | +0.029 |
| both (deploy) | +1.63 ± 0.21 | +0.78 | +0.014 | +0.004 | +0.163 | +0.047 | +0.038 |

- **Half the bench's gains since chain2 reach deploy.** The bench went 5.83 to 3.72, the deploy chain 6.40 to 5.35.
  The prior's inputs cost 1.6 DINO, where they cost 0.6 on the older chain.
- **On the per-window probes the prior's plan and its palette cost alike**, about +0.03 dino each, and together
  +0.038 on top of the 0.877 that A's shapes leave on real inputs.
- **The sheets** (`scratchpad/chain4/zoom_*_s100.png`): the prior's plan draws other content for the caption,
  clean but blobbier; its palette keeps the layout and recolours it off (a green house, a boat on solid red).
- **B has no share source at deploy.** bmshare1 reads each colour's share (trained on noised real shares, bnoise
  1.0); the prior gives a palette and a count. The palette arms feed it a stand-in that spreads the window evenly
  over the drawn colours, so they charge the palette and the missing shares together.

The scene prior is now as large a gap as A's shapes. Its sampler levers on the deploy chain are in
[part 35](35-caption-guidance-on-the-prior.md).

# Caption guidance on the scene prior (2026-12-10)

previous: [B cooled, merge back on, and the sampler re-swept](34-b-cooled-and-the-sampler-resweep.md) ·
[index](../8-any-vs-raster.md)

Read this before you set the scene prior's sampler for the deploy chain. chain4 (part 34) found the prior's plan and
palette cost 1.6 DINO at deploy, as large a gap as A's shapes. This part tries the prior's untried levers on the
deploy chain: caption guidance and a cooler cell temperature. The follow-ups are in
[todo/208](../../../../../todo/208-scene-prior-on-model.md).

All reads: the deploy chain (arp3c AR prior, cells T 0.8; A hold1 revise 0.3; B bmshare1 T 0.3, merge, revise 0.1),
`probes/palette/e2e_read.py` arm both, seeds 100-400, paired against chain4's unguided read with
`probes/palette/chain_paired.py`. Guidance is `null + w (caption - null)` on the cells' and the palette's logits
(`prior_ar.draw` cfg; the net trains with the caption dropped). The probes read "paired" are clip_probe_g and
dino_probe_g, where lower is better.

## Guidance 1.5 and 3, cells at T 0.7 (chain5)

| Prior | DINO | d DINO (95% CI) | stroke | stat_gap | clip paired | dino paired | lone1 |
|---|---|---|---|---|---|---|---|
| unguided (chain4) | 5.35 | | 0.635 | 0.387 | 0.831 | 0.915 | 0.038 |
| guidance 1.5 | 5.08 | -0.28 (-0.58 to +0.03), 4 of 4 | 0.585 | 0.223 | 0.820 | 0.910 | 0.044 |
| guidance 3 | 8.01 | +2.66 (+2.14 to +3.18), 0 of 4 | 0.636 | 0.447 | 0.883 | 0.938 | 0.057 |
| cells T 0.7 | 5.69 | +0.38, 2 seeds, 0 of 2 | 0.629 | 0.398 | 0.856 | 0.925 | 0.040 |

- **Guidance 1.5 helps on every seed**, and most on the set statistics: stat_gap falls to the real-input level
  (0.224), stroke by 0.050 (CI 0.024 to 0.077). The paired probes move 0.011 and 0.005, inside their noise, so it
  makes plans more typical rather than fixing single windows. It costs a few lone pixels (+0.006).
- **Guidance 3 overshoots**, the textbook way: DINO +2.7, regions 138 to 247, lone pixels +0.019, and the paired
  probes worse on every seed.
- **Cooling the cells loses** on both seeds read (+0.42, +0.34), with plainer, emptier plans; stopped after two.
- **The sheets with the real window beside them** (`scratchpad/chain5/zoom3_*.png`): guidance gets the rough
  category right more often (a crow, a planet, a ship, a penguin, a house, a sunset) and rarely the object (an
  hourglass, sunflowers, a mug, a couch) or a character (Kirby comes out orange, SpongeBob as generic figures). At
  guidance 3 identity reads better on perhaps a quarter of the windows, most of it colour (Kirby pink, SpongeBob
  yellow, a blue bluebird), while every picture gets busier. The paired probes do not see that gain.

The identity gains at 3 look like palette gains, so chain7 splits the weight (`prior_ar.draw` pcfg; `e2e_read.py`
`--pcfg`), and chain8 guides the cells alone.

## Split weights (chain7, chain8)

| Prior: cells / palette | DINO | d DINO against unguided | stroke | stat_gap | clip paired | dino paired | regions |
|---|---|---|---|---|---|---|---|
| 1.5 / 1.5 (chain5) | 5.08 | -0.28 (-0.58 to +0.03) | 0.585 | 0.223 | 0.820 | 0.910 | 161 |
| 2 / 2 | 5.56 | +0.21 (-0.27 to +0.68) | 0.607 | 0.203 | 0.845 | 0.918 | 185 |
| 3 / 1.5 | 5.91 | +0.56 (+0.21 to +0.90) | 0.625 | 0.206 | 0.849 | 0.920 | 168 |
| 1.5 / 3 | 7.26 | +1.95, 2 seeds | 0.603 | 0.374 | 0.869 | 0.921 | 241 |
| 2 / 1 (unguided palette) | 5.54 | +0.18; 2 / 2 +0.02 (-0.41 to +0.45) | 0.633 | 0.376 | 0.834 | 0.913 | 148 |

- **The palette's weight carries guidance 3's cost**: palette 3 reads +1.95 and the busiest plans (241 regions);
  cells 3 with palette 1.5 costs a third of that.
- **The palette's guidance is what fixes stat_gap**: with the palette unguided it stays at the unguided 0.38-0.40.
- **2 / 2 against 1.5 / 1.5 costs 0.48 DINO** (+0.06 to +0.91, worse on 4/4 seeds). Cells 3 at palette 1.5 was
  stopped at four seeds and cells 3 at palette 1 before it finished: neither can beat 2 / 2 on both judges below.

## Does the draw show its window's subject? (subject_match)

The sheets saw identity that the paired probes missed, so `probes/palette/subject_match.py` reads it directly: each
draw's SigLIP2 embedding retrieves among the 256 bench windows' full captions (`--text`, as the prior reads them;
the reals' own row is the ceiling) or among their real images. top5 is the share of draws whose own window ranks in
the first five, chance 2%. Differences are paired per window over 1024 draws (4 seeds); se about 0.017.

| Draws | caption top5 | caption top1 | real-window top5 |
|---|---|---|---|
| the real windows | 94.5% | 74% | |
| B on the real links (seeds 100, 200) | 90.6% | 66% | |
| A + B on the real plan and palette | 64.4% | 35% | 79.1% |
| prior's palette, real plan | 49.2% | 25% | 56.8% |
| prior's plan, real palette | 47.4% | 23% | 52.9% |
| deploy chain, prior unguided | 37.4% | 15% | 34.0% |
| guidance 1.5 / 1.5 | 50.7% | 24% | 46.0% |
| guidance 2 / 2 | 55.8% | 27% | |
| guidance 3 / 1.5 | 54.3% | 27% | |
| guidance 2 / 1 | 49.5% | 22% | |
| guidance 3 / 3 | 56.9% | 30% | 46.6% |

- **A loses the most subject**: 91% to 64% given real inputs, 26 points. B keeps it (91% of the reals' 94.5%).
- **The prior loses another 27 points unguided**, and guidance wins back 18 of them by 2 / 2. Above 2 identity
  saturates (+1 point at 3) while DINO pays 2.5.
- **Guiding the cells alone loses 6 points** (-0.062 ± 0.017 against 2 / 2), so the palette carries identity too,
  much of it colour: a blue bluebird, a pink Kirby.
- **The two retrievals agree on the order** but not the size: the real-window read counts a right subject in another
  layout as a miss, so guidance gains less there (+12 points against +13 to +20 by caption).

## The deploy setting (owner, 2026-12-10)

Guidance 1.5 / 1.5 is the realism optimum, 2 / 2 the knee for identity: +5 points of caption top5 for +0.48 DINO.
**The owner chose 2 / 2.** The chain with its settings is `probes/palette/deploy_chain.sh`. Its read: DINO 5.56,
stat_gap 0.20, caption top5 55.8%, against 3.72 and 64% on real inputs and 94.5% for the reals.

What is left, by caption top5: the prior 9 points (56% to 64%) and 1.8 DINO, A 26 points. A runs with no caption at
all: it reads the plan's DINO codes per 4 px cell, the palette and the count. Plan guidance on A (`a.pcfg`, `lu +
w (lo - lu)` with the plan dropped as A trained) is the first lever; the rest are in
[todo/218](../../../../../todo/218-a-keeps-the-subject.md).

The owner then chose to replace the chain with one model: [part 36](36-one-model-end-to-end.md).

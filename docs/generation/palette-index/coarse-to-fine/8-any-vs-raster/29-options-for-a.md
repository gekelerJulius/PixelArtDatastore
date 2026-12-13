# A step back on A: what it is, what is spent, and what is left

previous: [pick2: which critic's verdict picks better draws](28-which-critic-ranks.md) · [index](../8-any-vs-raster.md)

Written 2026-11-25 at the owner's request, after DDO on B became the deploy B (DINO 5.59) and DDO on A failed twice.

## What A is

A is a masked discrete diffusion over the window's links: for each pixel, four binary "same colour as this neighbour"
values (right, down and the two diagonals), about 16,000 a 64 px window. It conditions on the 16x16 plan (one DINO
code per 4x4 block), the colour count and the inside mask; it carries its own soft map between steps and reads
region features of the links it knows. Each step it gives every hidden link its own Bernoulli, commits the sq
schedule's share (512 steps), and flips committed links it now doubts (revise 0.3). Its loss is the BCE of each
hidden link alone. Regions are the connected components of joins.

## What is spent, and what that says

* **The sampler.** sq, the carried map, revision and the cooldown each paid; more steps (part 26), confidence order,
  temperature, sampled maps, belief and area revision (part 24) tie or lose. At 2048 steps a random-order draw is
  close to an exact any-order chain, and it ties 512, so the error is not in committing links together.
* **Size and loss.** Twice the width ties (part 23); the flip, self-flip and detail-token losses tie; a lower held BCE
  reads worse DINO (part 26). The data is not short: s64b holds about 2.5M windows.
* **Against a critic.** DDO on A failed at tau 0.01 and 0.1 the same way: it moved the link rate and scattered lone
  links (part 28). The link critic ranks worse than none; the RGB pick is capped at about -0.4 DINO.

So **A's conditionals are as good as this objective makes them, and the objective is the limit.** A per-link BCE
weighs every link alike. The judges read how links combine: a missing cut on a long edge merges two large regions
(one link in the loss, a layout change in the image), and a lone pixel needs eight cuts in agreement. Both errors
are cheap in the loss and expensive in the image. And any loss that pushes A's own draws down finds the same cheap
direction DDO found: every link is a free cell (learning 57).

## What is left, by kind

| # | option | what changes | why it might work | cost | odds |
|---|---|---|---|---|---|
| 1 | **Positive-only RL (RAFT)** | A fine-tunes on its own best-of-8 draws as the RGB critic picks them, beside the reals, LR 1e-5 | it has no negative push, so it has no free-cell route; it amortises a pick that pays -0.41 on two seeds | 1 h code, 3 card-h (16k draws) | 50% for -0.15 to -0.3 |
| 2 | **A topology-aware loss (MALIS)** | each link's BCE weighted by how many pixel pairs its value joins or splits | MALIS (Turaga 2009; constrained MALIS, Funke 2018) was made for exactly this graph: neighbour affinities whose components are the segments; it is the loss that sees a leak as a merge | 2 h code, 75-min fork | 30% |
| 3 | **Over-cut A, merging B** | A draws with a cut bias (an over-segmentation); B, fine-tuned on real links with random extra cuts, gives a real region's pieces one colour | it moves A's riskiest call (a missing cut) into B, whose moves are whole regions and where DDO works | 3 h code, a B fork + reads | 25% |
| 4 | **DDO on A with the cheap route closed** | DDO plus a penalty holding link share and lone share at the frozen copy's | it removes the move both DDO runs took; others may remain | 30 min code, 45 card-min | 15% |
| 5 | **A next-scale A** (VAR-like) | links drawn 8, 16, 32, 64 px in turn, each scale as one block | a push lands on a coarse block, not a cell; the ladder tested random order, not scale order | days | unknown |
| 6 | **An AR A over partition tokens** | raster order, each pixel picks which drawn neighbour it joins or a new region | always a valid partition; exact likelihood; the cooled AR prior beat the MDM prior by 0.6 DINO (part 25) | days | unknown; exposure bias (205) is the risk |
| 7 | **A continuous region map** | a flow draws the regions as an image of random region colours (as region_map_probe painted them); regions are the colour clusters | its output is smooth, so pathwise critics (DUO) apply: the one form that has polished a model here | days | unknown; edges must quantise to pixels |
| 8 | **Region-by-region A** | each step draws one whole region's mask | every move is a region, as in B | weeks | unknown |

Draw-time options stay the owner's: best-of-8 at deploy (-0.4, 8x draw time) and draft particles (4-8x). A
partition decode of A's links (mutex watershed) is cheap but is a correction of A's flaws, which the owner has ruled
out as the fix (corrections are symptoms).

## The plan

1. **pick7** (queued) reads whether the RGB pick still pays on the DDO'd B. If it does, RAFT (1) is next on A: it is
   the one adversarial form left that has no free-cell route, and its ceiling is the pick's.
2. **MALIS (2)** is the cheapest change to what A's loss sees. Code: `pad/gen/edgecol/malis.py` (4 ms a batch of
   32) and the recipes' `malis` weight. In the constrained passes every merge joins wrongly decided pairs only, so
   region sizes count them without label histograms. `malis1` (queued after pick7): hold1 at 1e-4, weight 1, 1 h,
   then 4 seeds against hold1 + ddo_b2 (DINO 5.59). If it gains, a plain-BCE control as long comes first.

## What came after MALIS (read 2026-11-25, papers/README.md)

* **Constrained MALIS** (Funke 2018, [1709.02974](https://arxiv.org/abs/1709.02974)) is still the last form of the
  loss: Kruskal on the whole map, one pass for joins with the true cuts at 0 and one for cuts with the true joins at
  1, a squared loss. Its own table: VOI 1.07 against 1.52 for the same U-Net without it.
* **Local shape descriptors** (Sheridan 2022, Nat. Methods) is the one independent comparison. On ZEBRAFINCH,
  MALIS read about as well as the plain MSE baseline, long-range affinities as an auxiliary read worse, and
  predicting LSDs beside the affinities read best on VOI and on edits needed. LSDs are each pixel's statistics of
  its own region inside a Gaussian window: the size, the mean offset and the covariance. The paper's reading: the
  extra task makes the net look past the boundary at the object's shape.
* **The mutex watershed** ([1904.12654](https://arxiv.org/abs/1904.12654)) trains short- and long-range affinities
  with a Dice loss. It changes the decoding, which is a correction of A's draw here, not a fix to A.
* **Topology losses** (Betti matching, [2407.04683](https://arxiv.org/abs/2407.04683); Topograph, ICLR 2025,
  [2411.03228](https://arxiv.org/abs/2411.03228)) keep a class mask's holes and components. A's regions are an
  unlabeled partition, which is MALIS's setting, so they do not carry.
* **For a sampler, not a segmenter:** a weight that depends on the true label moves the BCE's optimum, and A draws
  its probabilities as they are. Cross-region pairs far outnumber the rest, so one normalisation would push A to
  cut. `nets.a_loss` gives the join pass and the cut pass each half the term; the evals' link share shows any
  remaining shift.

So two cheap arms, not one: **malis1**, and **lsd1**, a head that predicts the 6 two-dimensional LSDs of the true
regions beside the links (an MSE term). Code: `arch.lsd` and `train.lsd` in both recipes, `nets.lsds` (sigma 3: a
13x13 window, each pixel's share of it, mean offset and covariance). The head is for training only, and draws ignore
it. lsd1 runs before malis1, since the paper's evidence favours it: hold1 at 1e-4, weight 1, 1 h, the same gate.
Seed 0 changed in every read (todo/210): A's region ids came from the unseeded global RNG. `draw_a` seeds it now,
and the seeds are split ([evaluation](../../../evaluation.md#the-chains-seeds)): gates on 100-400, against `base2`,
hold1 + ddo_b2 read again under the seeded draw. Seed 200 read in two processes gives 5.868 both times.

**lsd1 failed.** On seeds 100-400, paired, against hold1 + ddo_b2 (last.pt, 60 train-min):

| | DINO | CLIP | struct | stroke | stat_gap | lone | link share |
|---|---|---|---|---|---|---|---|
| hold1 + ddo_b2 | 5.83 | 2.34 | 0.614 | 0.638 | 0.211 | 0.061 | 0.722 |
| lsd1 | 5.81 | 2.41 | 0.642 | 0.650 | 0.146 | 0.053 | 0.739 |

DINO ties (-0.02; per seed -0.15, +0.08, +0.33, -0.33), CLIP and struct are worse, and A joins more than the reals
(0.739 against 0.722). The paired seeds differ by up to 0.33 between two As: pairing does not tame A-against-A
noise, as expected. best.pt was the step-0 eval, so gate reads now take last.pt. No plain-BCE control is owed.

**Why lsd1 failed** (`probes/palette/lsd_why.py`, CPU, the bench's held masks and the saved gate draws):

| theory | test | read | verdict |
|---|---|---|---|
| 1 the trunk already knew shape | ridge probe of the trunk features to the LSDs | hold1 R² 0.30-0.84, lsd1 0.62-0.97 | refuted: it learned |
| 2 the two terms fought | the terms' trunk gradients | LSD 0.3x the BCE's norm, cos -0.09; BCE 0.0561 to 0.0569 | small |
| 3 local shape was the gap | drawn-real W1 of each LSD on paired seeds | hold1 share 0.008, offsets 0.003, cov 0.007-0.011; real-real floor 0.011, 0.003, 0.003-0.006; lsd1 alike | supported: hold1 already matches |
| 4 the gap is past 13x13 | regions a window, size distribution | real 149, hold1 143 (136-149), lsd1 129 (126-133); log-size W1 0.068 to 0.093 | supported: lsd1 merges more |
| 5 a join bias | mean p on hidden links at 50% | both 0.6854-0.6855, truth 0.6853 | refuted |
| 6 follows leaks more | known cuts shown as joins, 5 and 15% | p on true cuts 0.057 to 0.256 to 0.486, both alike | refuted (both follow strongly) |
| 7 joins more at draw start | 90 and 99% hidden, first guess fed back | p within 0.003 of the truth, both | refuted |

So the head did its job and aimed at the wrong thing: A's local shapes were already right, and its error is the
region layout, which lsd1 made worse through the draw although no one-step test shows it (learning 60). MALIS
weighs exactly the merges that set the region count, so malis1 was better aimed, but it learns on the same
teacher-forced masks.

**malis1 collapsed and MALIS is closed for A.** At 30 train-min: link share 0.503 (real 0.722), lone 0.206, DINO
27.6; stopped. Equal halves for the join and cut passes gave cuts half the weight, and a sampler draws the shifted
rate. `probes/palette/malis_bias.py` reads each term's push on hold1's link rate, the sum of w (p - y) over hidden
links (> 0 cuts): plain BCE +0.0002 at 50 and 90% hidden; equal halves +0.012 and +0.215 (the mean |p - y| at 90%
is 0.192); each class keeping its share (now `nets.a_loss`'s form) -0.007 and +0.059. MALIS weights the links A
gets wrong, and with most links hidden those are leaks, so any normalisation still pushes A to cut. Not rerun.

**malis2: label-free weights** (owner: a variant that fits A). The weight reads A's own map only, the known links and
A's guesses with no truth (every link a join candidate in `malis.weights`), so each link's optimum stays P(y | x).
On hold1 the weighted error is +0.014 / +0.027 at 50 / 90% hidden (A over-joins the links that set the layout)
against +0.0002 unweighted. At 30 train-min (seed 0): DINO 5.51 to 5.07, CLIP 2.36 to 2.31, link share 0.718, but
lone 0.057 to 0.071, stroke 0.60 to 0.69, pixel 0.57 to 0.68; the weighted error fell to -0.001 / +0.015 and the
unweighted one to -0.002 / -0.007: A cut a little everywhere to stop the layout merges, which reads as specks. The
owner read the sheet as a clear gain. Gate read, seeds 100-400 against hold1 (DINO 5.83, CLIP 2.34, struct 0.614,
stroke 0.638, stat_gap 0.211, lone 0.062): at 30 min DINO 5.47 (better on all four seeds), CLIP 2.42, struct 0.626,
stroke 0.709, stat_gap 0.193, lone 0.073; at 60 min every judge worse (DINO 6.01, stroke 0.750), so the 4-hour
extension was cancelled. The paired sheets (`probes/palette/compare_sheet.py`) read as a tie to the owner, with
shapes a little firmer at 30 min. The layout gain is real and the specks are its price. Speck fixes queued: 15 min
of plain BCE from the 30-min checkpoint (malis2f), weight 0.3 (malis3), square-root pair counts (`train.malis_pow`
0.5, malis4); then a B that merges specks (option 3).

**malis3: weight 0.3** held the gain without the specks. Seeds 100-400 at 60 min: DINO 5.46 (all four seeds better
than hold1), CLIP 2.29, stat_gap 0.165, lone 0.063, link share 0.722 (real 0.722), but struct 0.664 and stroke 0.678.
The owner read its paired sheets as clearly better than hold1: cleaner regions, objects that hold together, fewer
specks. The control, hold1 with 30 min more of the plain BCE at 1e-4 (plainc), read DINO 5.74 (5.18 / 5.98 / 6.15 /
5.64), CLIP 2.45, struct 0.617, stroke 0.648: more training alone is about hold1, so the gain is MALIS's (malis3
beats plainc on three seeds of four). Trained on as malis3s, the LR x0.3 after 2 stalled evals (`train.plateau`).

The per-window region count is A's error, not its mean (`probes/palette/collapse_source.py`, seeds 100-400): with
the real plan 12.3% of windows draw over 2x the real regions and 17.9% under half (mean 143 against 149); with the
prior's plan 22.7% and 30.5%. Few draws are lone-pixel noise (under 1%): the noisy look is fragmentation.

**malis3s (malis3 + 120 min at 1e-4, MALIS 0.3) went back.** Seeds 100-400: DINO 5.68 (malis3 5.46; per seed 5.61
/ 6.04 / 5.75 / 5.31), CLIP 2.34, struct 0.642 (0.664), stroke 0.701 (0.678), stat_gap 0.202 (0.165), lone 0.068
(0.063), link share 0.725. Only struct improved. Its seed-0 evals read 5.09 / 4.80 / 5.42 / 5.07, so they gave no
warning: decisions use the 4-seed read of last.pt (owner 2026-11-25). The owner's eye calls it a tie with a wider
spread: more detail, which in some windows sits in the right places and
looks more real, and in others reads as speckle or is clearly worse. A wider spread is what a best-of-k pick can use.
The 60-minute malis3 stays the MALIS best. Next (owner 2026-11-25): if malis4 (sqrt counts) beats malis3, train it on
until it
stops improving and lower its LR there; if not, train malis3s on at 3e-5 (`scratchpad/queue_malis3l.sh`). **malis4
lost:** seeds 100-400 DINO 5.60 (5.47 / 5.65 / 5.40 / 5.89), CLIP 2.39, struct
0.666, stroke 0.660, stat_gap 0.297, lone 0.072 against malis3's 5.46 / 2.29 / 0.664 / 0.678 / 0.165 / 0.063.
Square-root
counts weaken the merge-tree weighting that made malis3's gain; only stroke improved. malis3l runs next.

**What MALIS buys and what it costs (CPU probes on the gate reads, 2026-11-25).** On 4 seeds DINO resolves about
0.3: hold1 to malis3 is 0.37 (4.7 SE), malis3 to malis3s 0.22 (1.4 SE) and to malis4 0.14 (1.2 SE), so those two
losses stand on lone, stat_gap, stroke and the sheets; `reread3` reads malis3 and malis3s on seeds 500-800 to see if
malis3 was a lucky pick. `probes/palette/region_sizes.py`: hold1 draws under half the real window's regions in 17.9%
of windows and over twice in 12.3%; malis3 12.6 / 15.6%, malis3s 15.4 / 15.7%, malis4 11.1 / 19.6%. MALIS turns
leaks into splits: regions of 256+ px lose 5.2 points of the inside pixels in malis3 (hold1 2.4, malis4 7.7) to
16-63 px pieces, and single specks hardly change. The count error (|log ratio| 0.53-0.56) does not move, and is not
the yardstick: a linear fit of the real count from colour count and plan leaves 0.60 (`count_pick.py`), so reals
given A's inputs vary that much; the balance of merged against split is. The oracle best of 4 seeds reaches 0.22, but
a pick by the predicted count gets 0.45-0.49, by the 4 draws' consensus 0.44-0.52, and by fewest lone pixels worse
(it picks merged draws): no deploy-time count pick pays. `malis_bias.py`: the weights sit on 0.2% of the hidden
links (pow 0.5 1.6%, pow 2 0.05%, about 5 a window), links A over-joins (+0.014 at 50% hidden; pow 2 +0.004); after
training A cuts a little on the plain links (-0.0015 at 50%, -0.004 at 90%), the balance of 0.7 BCE against 0.3
MALIS. By region size, the one-step link error of hold1, malis3, malis3s and malis4 differs by under 0.005 in every
bucket (`malis_where.py`): the arms differ only through the draw (learning 60).

The term's scale is a likely cause of the cost. Each window's MALIS weights sum to 1 whatever its hidden share r,
while its plain BCE total grows with r, so against the BCE MALIS is about 1/r strong: 9x at r 0.1, the last steps,
which set strokes and specks, against r 0.9, which set the layout. **malis6** is malis3 with each window's MALIS
scaled by its hidden share over the batch mean (`train.malis_rate`): the same total, moved to the layout steps.
Expected: merged as malis3's (12.6%), split, lone and stroke back toward hold1's. If it splits as malis3 does, the
cost is not the late steps and the next arm is option 3 (an over-cut A with a merging B).

So the truth-weighted objective changes are spent (learning 60, 61). The next arm trains A on what it does to its own
draws:
RAFT (option 1), if pick7 shows the pick still pays on ddo_b2; else over-cut A with a merging B (option 3).

3. **Over-cut A, merging B (3)** next if 1 and 2 tie, since it builds on the one thing that worked today.
4. Options 5-8 change what A is. They are heads-up items for the owner; 6 has the in-house evidence (the AR prior),
   and 7 is the one that would let DUO's pathwise training reach A.

**malis3l** (malis3s trained on 1 h at 3e-5) reads DINO 5.93, CLIP 2.45, stroke 0.667, lone 0.064 on seeds 100-400:
worse than malis3 (5.46) and malis3s (5.68), and level with hold1 (5.83). Its regions match malis3's (merged 12.9%,
frag 15.1%, 256+ share -0.073). The owner read the paired sheet (seed 100) as a tie or a slight edge for malis3l:
many objects clearer, with better regions and more detail, some draws clearly worse. More MALIS hours have read
worse on DINO each time (5.46, 5.68, 5.93), so the line is open between the judges and the eye; reread3 and
reread3l read all three on the fresh seeds 500-800 before anything builds on one of them.

## The merging B, queued after malis6 (owner 2026-11-25)

The owner moved option 3 up, beside an A that sees the palette (after malis6). B today never offers a region the
colour of a known touching one, so a split stays a split. `train.cut` fine-tunes B on real links where half the
windows are cut into 2-8 random Voronoi cells (`nets.extra_cuts`: region-shaped pieces, not specks) with that rule
off (`BDraw.merge`), so B must learn from context when a touching region is the same real region. **bmerge1**
(`scratchpad/queue_bmerge1.sh`) is the kill-gate, B alone on seeds 100-400: on cut real links with merge against
ddo_b2 on clean links (the ceiling) and on cut links with the rule (the floor), and on clean links with merge (does
it merge true cuts?). Passing reads within about 0.3 DINO of the ceiling, with clean links no worse; then an over-cut A
(`a.bias` below 0, or malis4) is chained with it. The risk is that A's extra cuts are not Voronoi-shaped; B trained
on A's own redraws (TODO's partial-redraw entry) is the fix if the chain loses what B alone gains.

## Eight seeds overturn MALIS (2026-11-26)

On seeds 100-800 (`probes/palette/eight_seed.py`, paired per seed, arm minus hold1, mean ± SE), no MALIS arm beats
hold1. DINO is within noise (malis3 -0.09±0.15, malis3s -0.20±0.13, malis3l +0.18±0.15) and CLIP ties. The
discriminators all find MALIS draws easier to tell from real ones: struct +0.030 to +0.062, stroke +0.032 to +0.059,
pixel +0.054 to +0.066 AUC, each 2-12 SE. Only stat_gap improves (malis3 -0.050±0.018). The 0.37 DINO lead malis3
read on seeds 100-400 was the seeds it was picked on. The owner's rule (most judges agreeing outweighs the eye) ends
malis3l, demotes malis5 (squared counts push the same way) behind pick7, and forks **pal1** (A + the palette) from
hold1 with plain BCE. malis6 still runs: MALIS is about 9x as strong on the last, fine-detail steps, which matches
the stroke and pixel tells, and malis6's hidden-share scaling is the direct fix.

**Fewer A steps for evals** (`probes/palette/step_count.py`, seeds 100-400): DINO for hold1 / malis3 reads 20.1 / 19.1
at 32 steps, 12.9 / 12.7 at 64, 8.3 / 7.9 at 128, 6.10 / 6.00 at 256, 5.83 / 5.46 at 512. The pixel AUC is 0.94 at
32 steps and 0.62 at 256. 256 looks like 512 on the sheets and halves A's draw (104 s of a seed's ~276 s), but it
narrows malis3's lead to 0.10 DINO and flips CLIP, so gate reads stay at 512.

**malis6** (hidden-share scaling) read worst of all on 8 seeds: DINO -0.04±0.14, CLIP +0.13±0.06, stroke +0.075,
pixel +0.079 AUC, stat_gap +0.054, lone pixels +0.010 against hold1. Its seed-0 eval at 30 min had already shown the
tell: DINO 5.03, but pixel AUC 0.68 and lone 0.070. Five MALIS arms now share it, so the line ends, and malis5 is
cancelled. Label-free MALIS buys a DINO glance and pays in specks and strokes that every pixel-level judge sees.

**pal1** (A + the palette, plain BCE, 1 h from hold1) lost on 8 seeds: DINO +0.28±0.12, CLIP +0.18±0.05, pixel
+0.066; bce50 0.0564 against 0.0566. Dropped. The control **hold1last** (hold1 trained on 1 h with nothing new)
shows training on alone costs about 0.05 pixel AUC, so forks are read against it too; the MALIS and pal1 verdicts
hold against it.

## The merging B wins (2026-11-26)

**bmerge1** on real links (seeds 100-400): cut links with merge DINO 3.34 (ddo_b2 clean 2.02, cut with the touch
rule 8.76), so it recovers most of the cut but misses the 0.3 bar; clean links with merge 1.93 against 2.02, better
on CLIP, pixel, stat_gap and lone, worse on struct. **bmh1**, the deploy chain (hold1 + bmerge1, merge on) against
hold1 + ddo_b2 on seeds 100-800: DINO -0.36±0.10, stroke -0.035±0.003, lone -0.008, stat_gap -0.021±0.009, CLIP
and pixel ties, struct +0.016±0.007 and colour +0.013±0.007 worse. Most judges agree: bmerge1 is the deploy B
candidate. The sheets show why: where A drew a region as an outline with a hollow inside, B now fills it as one.
**bmerge2** trains it 2 h more, then the same read.

**MALIS without the plain loss (malis7, owner 2026-11-26).** `probes/palette/malis_grad_share.py`: on hold1 the
links whose ends A already joins (83% of the hidden links at 50% hidden) carry 47% of the plain BCE's gradient, the
top 1% of the links that merge (0.2% of the hidden ones, error 0.135 against 0.020) 0.7%. The plain loss barely
presses the links that set the layout. MALIS alone would train about 5 links a window and leave the rest to drift,
the measured cause of its specks, so `train.anchor` swaps the plain BCE's target for frozen hold1's probability:
the truth reaches A only through MALIS (0.3), and every other link is held where hold1 has it. From hold1, 1 h,
read on seeds 100-800 against hold1 and hold1last. If the specks stay away but nothing gains, MALIS on true
context is spent, and the layout pressure moves onto A's own draws.

**malis7 read** (seeds 100-800): against hold1 DINO -0.19±0.07, struct +0.041±0.008, stroke +0.072±0.005, lone
level; against hold1last DINO -0.01±0.11, struct +0.029±0.005, stroke +0.086±0.007, stat_gap +0.045±0.016. The
anchor kept the specks away (seed-0 lone 0.057 at 30 and 60 min, hold1's 0.057), but the stroke tell stayed: it is
not drift on the plain links, it is how MALIS has A draw borders. The paired sheets show bolder, flatter shapes
(filled discs, whole houses) and also long straight edges and banded skies where reals have texture. The DINO gain
is training on (hold1last's). Truth-context MALIS is spent; layout pressure on A's own draws waits on pick7.

**soup5**, the owner's mix (2026-11-26): the weight average of hold1last and malis7, half each
(`probes/palette/soup.py`, both forked from hold1). Against hold1last: CLIP -0.144±0.034, DINO -0.12±0.10, struct
+0.026±0.006, stroke +0.040±0.007, lone level. Against malis7: CLIP -0.153±0.047, stroke -0.047±0.006, stat_gap
-0.038±0.012, struct level. Both FDs beat both parents, and half of malis7's stroke tell goes; the struct tell stays.
The sheet keeps malis7's whole objects with fewer bands.

**soup3** (30 % malis7, 70 % hold1last) against hold1last: DINO -0.21±0.11, CLIP -0.134±0.024, struct +0.007±0.004,
stroke +0.030±0.007, lone level. Against soup5: struct -0.019±0.006, stroke -0.010±0.002. The CLIP gain holds at a
third of the MALIS dose while the struct tell almost goes: the tell grows faster than linearly with the dose.

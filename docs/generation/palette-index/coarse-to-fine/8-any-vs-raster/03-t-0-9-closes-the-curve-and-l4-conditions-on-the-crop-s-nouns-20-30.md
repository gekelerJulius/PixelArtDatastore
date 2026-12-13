# T 0.9 closes the curve, and L4 conditions on the crop's nouns (20:30)

previous: [Raster at T 1.0, the copy-only rows, and queue50
(15:15)](02-raster-at-t-1-0-the-copy-only-rows-and-queue50-15.md) · part 3 of [ANY against
raster](../8-any-vs-raster.md)

Read before you add, judge or drop a condition on any stage. It holds the last point of rule 14's sweep, the
argument (with the owner, 20:00-20:30) for what a deployable condition is and what "the model does not read its
condition" means, and the run built from it, queue53.

## Raster against ANY at T 0.9: raster stays

L2 on real 4 px layouts, the bench of part 2, seeds 0 and 1000:

| arm, T 0.9 | seed | stat_gap | FD32 | clusters | sig_hit | struct |
|---|---|---|---|---|---|---|
| raster v2 | 0 | 0.511 | 14.90 | 0.875 | 0.383 | 0.690 |
| raster v2 | 1000 | 0.459 | 15.41 | 0.850 | 0.461 | 0.689 |
| ANY conf | 0 | 0.471 | 15.94 | 0.825 | 0.484 | 0.713 |
| ANY conf | 1000 | 0.437 | 15.80 | 0.825 | 0.367 | 0.706 |

Raster's whole curve:

| T | FD32 | struct | stat_gap |
|---|---|---|---|
| 1.0 | 20.4-21.0 | 0.635-0.689 | 0.18-0.28 |
| 0.95 | 15.75-17.50 | 0.561-0.564 | 0.14-0.19 |
| 0.9 | 14.9-15.4 | 0.689-0.690 | 0.46-0.51 |

- **Raster is at or ahead of ANY on FD32 and struct at every T**, so L4 and L2 stay raster for good. ANY's sig_hit lead
  stays in the seed noise (0.367-0.484 against 0.383-0.461).
- **0.95 is raster's best T, and 0.9 is too cold.** FD32 still falls, but stat_gap goes up 2.7x with run length
  (`run_px`) as the worst stat, and struct comes back to T 1.0's level. Cooling draws runs of one colour longer than
  the data's, and the pixel critic sees them first. A chain that cools a stage to hide a gap trades it for this tell.

## What a deployable condition is

The plan of 20:15 (part 2's last section) is withdrawn. The owner's objection, and it holds: at deploy there is no
image, so there is no vector to degrade. Noise or PCA on the image's own vector only makes a model tolerate a vector
something else must still supply. A neighbour's vector (IC-GAN) needs the 2.55M-vector database at deploy and, from
SIGC's ret arm, is a weak signal (cos 0.80 to the own, 0.72 for a random real). What deploy has is a person's words.
That leaves two clean designs:

1. **The crop's own nouns (built, queue53).** Each training window goes through SigLIP2 on the fly and the frozen noun
   head (`pad/nouns.py`, P(yes) >= 0.35, precision 0.877, about 12 nouns a row). The nouns are true of the crop rather
   than of the whole scene's caption, and every row has them, where 94% of data v2 has no caption. About 12 words is
   what a person types, not a read-back of the image, and deploy needs only the 2,000-word vocabulary.
2. **An image vector sampled from a prior given the nouns** (unCLIP, Ramesh et al. 2204.06125). This is the only
   honest use of an image vector, and the one place noise on the training vector belongs, to absorb the prior's
   error. It is worth building only once the nouns are shown to be read.

A caption's SigLIP2 text vector was the third option. It is dropped: it exists for 6% of rows, and it describes the
whole scene, not the crop.

## What "the condition is not read" means

Every stage so far was said not to read its condition: shuffling the caption cost L4 1.3-1.5% of held-out CE, L2's
vector 0.01%. The owner's correction, which this section records so the claim is not made that way again:

- **One loss serves both jobs.** Next-token CE drops through the condition only by the information the condition
  carries about the image. A dozen nouns hold a few dozen bits against the thousands in a 256 px window, most of
  which the neighbours already predict. A small shuffled-against-true gap is what a model that does read its
  condition shows, so the gap alone says little.
- **The suite measures realism, not adherence.** stat_gap, FD32, clusters, sig_hit and struct all ask whether draws
  look like the data. A model that draws good scenes for the wrong nouns passes every one. Only cap_cos and cap_r1
  read the prompt, and they read captions most rows lack.
- **The order is objects first, then following.** A model that cannot yet draw a coherent object cannot draw the one
  it is told to. Prompt alignment is learned late and keeps improving after image quality looks flat. Guidance
  helps exactly then: it amplifies the weak conditional signal at draw time.

## queue53: L4 with nouns (from 20:30)

queue53 stops queue52's zero-vector L4 at its first save (`stop_run.sh`). It warm-starts from `l4s2/last.pt`
(812 train min) in its own directory, `scratchpad/l4n`, so `l4s2` stays the zero arm's record. The vector stays
zeroed (`SIGC_DROP=1`). `scratchpad/l4_ar.py` with `NOUN=1`:

- a zero-initialised `Linear(2000, D)` on the noun flags joins the per-sample bias. The flags are dropped for 10% of
  samples, and cfg 3's unconditional half drops them too;
- the noun flags are read off the window as trained, cut to its scene's box, through `pad.gen.siglip.Sig.prep` (the
  stored vectors' preprocessing);
- the draws take the noun sets of 128 training windows, never the graded reals' (rule 4);
- each eval logs `nouns explain` (held-out CE with the batch's nouns against a shuffled set) and, on the draws,
  `noun_f1` (the head's nouns on each draw against its given set) beside `noun_f1_shuf` (against another draw's set).

**How it is judged, in two phases.** Until structure is matched, adherence is not expected, so the gate is realism:
FD32, struct and clusters at the zero arm's level (part 2's queue51 table, zero: FD32 32.10, clusters 0.50, struct
0.692, at T 1.0 and cfg 3), or better. Adherence is read as a trend over many evals, never at the first one: a flat
`noun_f1` early is no stop signal.

**Expect** realism level with the zero arm at the first evals; `nouns explain` a fraction of a percent, growing;
`noun_f1` above `noun_f1_shuf` by a little, the gap widening as struct falls. SigLIP2 on 16 windows a step should
add about 20% to the 0.9 s step.

**Then:**
- realism drops below the zero arm's range for two evals: stop, and look for a pairing bug first (rule 7);
- realism level, `noun_f1` gap growing: keep training, the case the owner expects;
- struct matched and `noun_f1` still at the shuffled level: add pressure, a higher cfg on the nouns, or design 2;
- the step cost well above 20%: precompute the nouns for a few fixed windows per scene.

The REPA SigLIP target is still the whole scene's stored vector, not the crop's. Changing it now would confound the
nouns run, so it is left for the next restart.

## 20:40: the nouns cost 33% a step, and queue55 adds a shortcut

queue53 started at 20:30. Its noun sets read 11.8 nouns a window, and the words fit the scenes ("sky cloud night moon
map spaceship"). It took 4.0 min for 200 steps, against 3.0 before, 33%. The CPU cannot take the vision tower over:
SigLIP2 runs at 1.0 image/s on cores 8-19, against about 16 a step. A cache of nouns for random crops buys little,
because a 72 h run sees each of the 2.55M scenes once or twice.

The shortcut: a scene that fits the 256 px window is its own crop, and its stored vector is already SigLIP2 of it, so
the head reads that. This covers 40% of data v2, and only crops of bigger scenes run the tower. The owner's rule
(over 20%, switch at once): queue55 stopped queue53 with `stop_run.sh` and resumed `l4n/last.pt` on it. It runs
3.6 min for 200 steps, 20% over the vector-free run, as expected. A shortcut window is read at native pixels, a tower
window at its 2 px cells. Both read the same
nouns at this level, and `noun_f1` reads the draws the second way.

A cache of fixed windows (about four a scene, about 8-12 h of card once) pays only when a second stage needs crop
nouns.

## 21:50: the first eval, 3,250 steps in: the draws already follow their nouns

At train minute 883 (step 61250, 3,250 steps since the switch), EMA weights, T 1.0, cfg 3, 128 draws:

| arm | stat_gap | dino FD32 | clip FD32 | clusters | sig_hit | struct | noun_f1 | noun_f1_shuf |
|---|---|---|---|---|---|---|---|---|
| zero (queue51) | 0.573 | 32.10 | 14.77 | 0.500 | 0.156 | 0.692 | | |
| ret (queue51) | 0.628 | 32.12 | 14.65 | 0.375 | 0.133 | 0.746 | | |
| nouns | 0.635 | 32.75 | 14.34 | 0.400 | 0.180 | 0.754 | 0.165 | 0.106 |

- **Realism is level with the vector-free arms.** Every metric sits inside the spread the three queue51 arms showed on
  the same weights: clip FD32 and sig_hit are the best of them, and struct, clusters and dino FD32 are at the worst
  edge. That is not the "below the zero arm for two evals" stop.
- **The draws follow their nouns already.** noun_f1 is 1.56x its shuffled level (0.165 against 0.106): the head finds
  a draw's own nouns in it more often than another draw's. The early phase was expected to show none, so the stage
  already draws some objects it is asked for.
- **Held-out CE does not see it yet**: nouns explain -0.15% (raw) and -0.02% (EMA), inside the ±0.2% this line moves
  for a condition that is known to be absent. This is part 3's point about CE: the draws move first.

A flaw in the CE lines, for the next restart: `ce()` with `drop=False` passes the stored vector, which this run never
sees in training (`SIGC_DROP=1` zeroes it only when `drop`). So the true- and shuffled-noun lines both carry an unseen
vector (a fair pair, off the run's own condition), and "without the vector" also drops the nouns. Fix: zero the
vector in eval when `SIGC_DROP >= 1`, and pass `nh` to the `nosv` line.

**Then:** keep training (the second case of the list). Next eval at train minute 943 (about 22:50). Expect noun_f1's
gap to hold or widen and realism to stay in the arms' band. A gap that closes over two evals means the early gap was
draw noise; 128 draws give noun_f1 a standard error of about 0.01-0.02, so 0.06 is several of them.

## 22:20: queue56, a first look at the draws

queue56 resumes `l4n` (step 62450) with two changes to the eval only: it saves a sheet of 32 draws with the nouns
given and the nouns the head finds (`scratchpad/l4n/draws_<tag>_<step>.png/.txt`, `reals.png` beside it), and the
CE fixes above. The fixed lines read: vector explains 0.00% (zeroed in both, as it must), nouns explain 0.34% (was
-0.02% with the unseen vector). The suite at once on resume: noun_f1 0.177 against 0.116 shuffled, clip FD32 15.54,
clusters 0.375, struct 0.711, stat_gap 0.356.

What the sheet shows, beside the 32 bench reals:

- **No object is drawn.** The draws are patches of flat colour, with no outline, no figure and no readable shape. The
  reals hold a pigeon, a knight, a robot, faces, a car. Struct (0.711) is this gap.
- **Colour and coarse layout follow the bench real, not the nouns.** Each draw takes its real's palette (the hop fills
  from the real's own colours) and often its rough split: dark below an orange band, white verticals for the cathedral,
  cyan and white for the shark. The caption and palette are the bench real's; the nouns come from an unrelated training
  window. So the eval asks for "robot desert car" in the pigeon's colours, and the conditions disagree.
- **Adherence is scene-level only.** The found nouns are mostly sky, cloud, landscape, water, mountain. Landscape sets
  match (draws 8, 19, 23, 26); character and face sets (16, 18, 20, 22) find nothing of a person. The 1.5x noun_f1 gap
  is the sky-and-horizon nouns, which a blue top half can carry.
- **Artefacts:** horizontal streaks along the raster order (rows 1, 3 and 4 of the sheet), speckle in dark draws, and
  one near-black draw.

**Then:** keep training (nothing here is a stop), and read noun_f1 on the person and object nouns, not only the mean.
A fair adherence test gives each draw the nouns of its own bench real's crop (still no image to the model), so the
conditions agree. That is an eval change, for the next restart.

## 23:10: L4 has been on a plateau since about train hour 5

L4's EMA evals over its whole run (cfg 3, T 1.0; the held-out set changed with data v2 at about hour 8):

| train h | held-out CE | dino FD32 | clip FD32 | struct | clusters |
|---|---|---|---|---|---|
| 1.7 | 0.664 | 41.6 | | | |
| 2.7 | 0.602 | 34.5 | | | |
| 4.7 | 0.576 | 31.7 | 16.2 | 0.705 | |
| 6.8 | 0.565 | 31.3 | 16.5 | 0.727 | 0.40 |
| 7.7 | 0.560 | 29.9 | 14.6 | 0.754 | 0.43 |
| 13.5 (v2) | 0.5442 | 32.1 | 14.8 | 0.692 | 0.50 |
| 14.7 (v2) | 0.5447 | 32.7 | 14.3 | 0.754 | 0.40 |
| 15.2 (v2) | 0.5445 | 32.8 | 15.5 | 0.711 | 0.38 |

The CE gain per hour fell from 0.09 to 0.005 by hour 7, and it is about 0 on data v2. After hour 5 every image
metric stays inside its seed noise (dino FD32 1-2, struct about 0.03), through three condition changes and a 17x data
change. Only noun_f1 has room to move, and it has two points so far.

**Then (agreed with the owner, 23:10):** the 23:30 eval decides. If it is flat again, more L4 steps are no longer
the default: run the weakness review on L4 and pick a structural change. A clear gain reopens "keep training".

## 23:30: the eval at step 65800: realism flat, adherence rising

| eval | train h | nouns explain | dino FD32 | clip FD32 | struct | clusters | stat_gap | noun_f1 | shuf |
|---|---|---|---|---|---|---|---|---|---|
| 21:50 | 14.7 | (broken line) | 32.75 | 14.34 | 0.754 | 0.400 | 0.635 | 0.165 | 0.106 |
| 22:20 | 15.2 | 0.34% | 32.83 | 15.54 | 0.711 | 0.375 | 0.356 | 0.177 | 0.116 |
| 23:30 | 16.0 | 0.39% | 32.73 | 14.85 | 0.683 | 0.400 | 0.525 | 0.190 | 0.104 |

- **Realism is flat**, the fourth eval in the band since hour 5, so the plateau holds.
- **Adherence rises**: the noun_f1 gap is 0.059, then 0.061, then 0.086. The sheet (`draws_ema_65800`) shows the
  first figures: draw 11 is a robot-like figure where a robot was asked, and the head finds a person's parts in draws
  0, 3, 16 and 24. The rest is still flat colour, with raster streaks and one black draw (28).

**Then:** as agreed at 23:10, the weakness review of L4 runs now, while queue56 keeps training (the nouns still
move). The next run comes from what the review finds.

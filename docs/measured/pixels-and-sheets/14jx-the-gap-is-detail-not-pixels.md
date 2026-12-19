# § 14jx. Gate 6: the projected sampler draws clean pixel art and the remaining gap is detail. SigLIP's whole fake/real separation is the pref axis (0.838 -> 0.474 with it projected out), fakes draw edge share 0.09 against their own prompts' reals' 0.156, and no sampler setting raises it (2026-10-21)

Gate 6 of [the first approach](../../generation/first-approach.md), the LoRA
on top of § 14jw's projected sampler. Probes: `probes/iris_caption.py`
(tagged LoRA), `probes/iris_palsample.py` (sampler, `PALFIT`, `ETA`),
`probes/pix_render.py` (MaskGIT refiner), `probes/c2st.py` (both critics),
`probes/palfit.py`.

**Bench.** 64 held-out captions, each sampled at its real image's native
size and scored against that same real, so content and canvas match and only
the drawing differs. There are two critics. The pixel critic is a small CNN
C2ST on 32² native crops with >= 4 colours. Flat crops are dropped because
the first critic ranked backdrops and nothing else. The SigLIP critic is a
logistic probe on SigLIP2 vectors. Both report held-out AUC with a bootstrap
CI, where 0.5 is indistinguishable. LoRA `s1800` is rank 64 with tagged
captions, 1,800 s of training, step 2,431, and **under a tenth of one epoch**
of 24.9k images. The sampler runs at CFG 3, shift 4, 50 steps, k = 4 grid,
16-colour Oklab palette.

| arm | pixel C2ST | SigLIP C2ST | pref | edge p50 |
|---|---|---|---|---|
| pal (projected sampler) | 0.689 | 0.844 | 2.84 | 0.089 |
| + refiner v1 (synthetic blur) | 0.641 | 0.841 | 2.90 | 0.107 |
| + refiner v2 (real Iris x0 pairs) | 0.634 [0.532, 0.731] | 0.838 | — | — |
| dith arm | 0.631 | 0.829 | 2.90 | 0.093 |
| pal, `PALFIT=resid` | 0.648 | 0.827 | 2.88 | 0.093 |
| pal, CFG 2 | 0.729 [0.637, 0.812] | 0.911 [0.856, 0.958] | 2.40 | 0.073 |
| dith, ETA 0.5 | 0.635 [0.533, 0.734] | 0.822 [0.747, 0.887] | 2.90 | 0.053 |
| dith, ETA 1.0 | 0.823 [0.746, 0.891] | 0.927 [0.879, 0.966] | 2.77 | 0.037 |
| real (matched) | — | — | 3.60 | 0.156 |

The edge share is the share of 4-neighbour pairs differing by more than 0.06
Oklab. Real matched images are isolated-pixel 0.051, 25 colours p50, and
Lightness range 0.59.

**Reading it.**
* **SigLIP is reading quality, not medium.** Pref alone separates fakes from
  reals at AUC 0.798. With the pref direction projected out of the vectors,
  the 0.838 critic falls to 0.474, which is chance. Every visible pair
  (`pairs_v2`) is clean, crisp pixel art that follows its prompt. The reals
  are denser and more textured.
* **Detail is the measured form of that gap.** Fakes draw edge share
  0.07-0.11 against 0.156. Two of 64 are outright failures: a blob, and
  creature noise.
* **The sampler cannot buy detail.** CFG 2 loses on every axis. Stochastic
  sampling (DDIM-eta on the flow) *lowers* the edge share, from 0.09 to 0.05
  to 0.03. Re-noising and re-predicting averages away the detail the
  projection snapped. So ODE mode-averaging is not the cause: the network's
  own x0 is sparse. That leaves training, and s1800 has seen under 10% of an
  epoch.
* **Softness was the palette fit, and it is fixed without moving either
  critic.** 60% of generated palette colours have a twin closer than 0.04
  Oklab, against 21% in real 16-colour palettes. Merging twins at 0.05 takes
  soft p50 to 0.024, real k16's level, with both critics unchanged. The
  interior-first fit (`PALFIT=resid`) recovers blurred real palettes closer
  than plain k-means (`probes/palfit.py`): true->fit -0.0041
  [-0.0061, -0.0019] of 0.0426, invented colours -0.0054 [-0.0071, -0.0038].
* **Tags half-work.** "crisp" and "soft" move softness in the right direction
  but not far enough: soft 0.365 against 0.640, where reals are 0.000 against
  0.572. The "dithered" tag is ignored (0.007 against untagged 0.014, where
  reals are 0.090). The refiners add dither (0.019-0.027) and are the arm the
  pixel critic likes best.

**What it leaves.** The grid and palette are exact by construction. Pixel
C2ST sits at 0.63-0.69 and SigLIP at ~0.83, both above the bar. The gap is
detail and it is the network's. The next steps are, in order:
1. Train the LoRA well past one epoch, with a detail tag. `style` now
   returns the edge share, and its terciles (0.146 / 0.241) tag captions
   "dense intricate detail" / "simple sparse detail".
2. Bench on own tags and with "dense" forced.

## Follow-up: more training does not buy detail, and neither does the sampler

**Training is flat.** The tagged LoRA was paused at `s9000` (9,000 s, step
17,008, ~0.7 epoch, 7x `s1800`'s steps). Held-out eval loss at t = 0.1 moved
0.0415 -> 0.0408 between 1 h and 2 h. On the same bench:

| run | pixel C2ST | SigLIP C2ST | pref | edge p50 | fg edge >= 144 px |
|---|---|---|---|---|---|
| `s1800` pal, `PALFIT=resid` | 0.648 | 0.827 | 2.88 | 0.093 | 0.116 |
| `s9000` pal | 0.663 [0.563, 0.751] | 0.854 [0.780, 0.917] | 2.81 | 0.076 | 0.122 |
| `s9000` dith | 0.668 | 0.858 | 2.92 | 0.097 | — |
| `s9000` pal, shift 2 | 0.769 [0.680, 0.846] | 0.869 [0.800, 0.926] | 2.87 | 0.079 | 0.124 |
| `s9000` pal, shift 8 | 0.703 [0.606, 0.789] | 0.859 [0.789, 0.921] | 2.86 | 0.077 | 0.117 |
| real (matched) | — | — | 3.60 | 0.156 | 0.264 |

**The bar is reachable.** 64 other gated reals, each the nearest canvas to
one bench real, scored as if they were fakes (`probes/c2st_floor.py`): pixel
C2ST 0.429 [0.330, 0.531], SigLIP 0.418 [0.322, 0.516]. Neither critic
separates real from real, so the fakes' 0.66 / 0.85 is the drawing. At
n = 64 a tie cannot be told from 0.6, so a claimed pass is re-run larger.

Every `s9000` number sits inside `s1800`'s interval or slightly worse. The
extra steps shortened foreground colour runs (2.3 px against 3.4 for both
`s1800` and the reals) without adding edges over 0.06 Oklab: more
low-contrast steps, not more structure. Background share rose 0.35 -> 0.40
against the reals' 0.28.

**Confounds, each settled on saved data or a run.**

| cause | test | verdict |
|---|---|---|
| too little training | `s9000` against `s1800` | refuted (table above) |
| train and sample sizes differ | both at 4x native, one 16 px patch = 4x4 art pixels | refuted |
| the 16-colour palette loses edges | reals cut to 16 colours by the same fit: 0.156 -> 0.149 | refuted, 0.007 of a 0.067 gap |
| the palette projection flattens | grid-only arm 0.092 against pal 0.089 | refuted |
| the metric sees only faint shading | fakes have about half the reals' edges at every threshold 0.12-0.30 | refuted |
| sparse training data | train set edge p50 0.190, denser than the bench's 0.156 | refuted |
| large canvases rare in training | 37% of the train set is >= 144 px, edge p50 0.175 | refuted |
| stochastic sampling | eta 0.5 / 1.0: 0.053 / 0.037 | refuted, it lowers detail |
| CFG | CFG 2 loses on every axis | refuted downward; 4.5 dropped (see below) |
| noise shift against canvas | shift 2 loses on both critics; large-canvas fg edge unchanged | refuted: 2 and 8 both lose pixel C2ST, large-canvas fg edge 0.124 / 0.117 |
| fakes ignore the prompt's density | per-image fake/real edge correlation +0.17-0.20 | partly confirmed |

The gap is concentrated on big canvases: under 144 px native, fakes draw
foreground edge 0.199 against 0.240; at 144 px and up, 0.107-0.122 against
0.264, with longer runs. 100 steps, CFG 4.5 and shift 1 were dropped from
the sweep, since every move away from the defaults lost, and are retested on
whichever LoRA wins next.

**Reading it.** A flow-matching MSE target is the conditional mean of x0. At
low t, where several detailed drawings fit the noisy input, the mean is
smooth, and the projection snaps a smooth field to flat regions. More steps on
the same objective converge on the same mean, which is what the flat eval loss
and the flat critics say. The objective has to change.

**What runs next** (`probes/iris_caption.py`, both terms on the predicted
clean image `avg_pool(x_t - t v, k)`, only at t < 0.5 where a sharp answer
exists, each weighted by the VQGAN adaptive rule against the MSE gradient):
* `DETAIL=map`: 8 px windows of soft edge share at native and 2x pooled
  scale, matched to the training image's. Matching per window says where
  detail belongs, and the pooled scale stops isolated-pixel noise passing for
  detail (CPU check: reals score the minimum, flat 0.027, noise 0.171). The
  pull is normalised by the gap's own size, so it fades to zero at the target
  (0.088 -> 0.002) instead of overshooting.
* `ADV`: a patch discriminator. Instance noise 0.02 + 0.2 t on both inputs
  hides the two cues that are not detail (exact palette colours in the
  reals, the honest blur of a noisier t); it skips its update while its EMA
  accuracy is over 0.9, and the adaptive weight caps its pull on the
  generator at ADV x the MSE gradient. Its accuracy near 0.5 reads as no
  signal, not as a result.
Each arm is 1 h from `s9000` and is read on this bench, whose critics are
retrained from scratch and never seen by the training discriminator. An edge
gap that overshoots above zero, isolated-pixel share above the reals' 0.051,
or a pixel C2ST that falls while pairs look noisy, means the term is gamed.

## Result: the detail map closes the pixel gap in one hour; the first critic arm fed the LoRA noise

**Forcing "dense intricate detail" into every prompt** (`s9000`, no training)
raised edge p50 0.076 -> 0.121 and cut background share 0.40 -> 0.30, but
moved neither critic (pixel 0.656 [0.559, 0.748], SigLIP 0.838). The model
can draw denser on request; edge share alone is not what the critics read.

**`DETAIL=map`, `EDGE=0.5`, 1 h from `s9000`** (step 7,188):

| arm | pixel C2ST | SigLIP C2ST | pref | edge p50 | fg edge >= 144 px | soft | isolated |
|---|---|---|---|---|---|---|---|
| `s9000` pal | 0.663 | 0.854 | 2.81 | 0.076 | 0.122 | 0.540 | 0.030 |
| map pal | **0.513 [0.414, 0.610]** | **0.689 [0.594, 0.780]** | 3.34 | 0.151 | 0.249 | 0.295 | 0.040 |
| map dith | 0.565 [0.459, 0.663] | 0.754 [0.667, 0.835] | 3.37 | 0.169 | — | 0.420 | 0.060 |
| real | 0.429 (real vs real) | 0.418 (real vs real) | 3.60 | 0.156 | 0.264 | — | 0.051 |

The pixel critic is inside the real-vs-real interval; SigLIP has come down
from 0.854 to 0.689 and is the gap left. Held-out flow loss at t = 0.1 also
*fell*, 0.0428 -> 0.0390 between the two evals, so the term did not trade
denoising for texture. No gaming flag fired: edge share sits under the
reals' (0.151 against 0.156), isolated pixels under theirs (0.040 against
0.051), and by eye the pairs are denser, crisper and on-prompt. Foreground
runs are still short (2.5 px against 3.4). One content defect is visible:
a square lighthouse scene drawn sideways (`s9000` drew it upside down),
which is the trainer's 90/270-degree turns of square images; `ROT=0` keeps
the left-right flip only.

**The `ADV` arm failed from step 1.** Its critic sat at ln 4 (accuracy
0.500) for 4,000 steps while generator loss grew 0.5 -> 10-40, and held-out
loss at t = 0.1 went 0.039 -> 0.103; it was stopped at 2,100 s and not
benched. The same critic separates real from half-blurred real on CPU in
150 steps (`scratchpad/advcheck/d.py`, accuracy 0.61 by 600, with or without
spectral norm and instance noise), so the critic can learn; an x0 at t < 0.5
is close to its real and the instance noise covers the rest. The design
error was the adaptive weight: it scales the adversarial gradient to ADV x
MSE's whatever the critic knows, so it is a floor as well as a cap, and an
untrained critic's gradient went into the LoRA at half MSE's strength. The
trainer now gives the critic 1,000 steps alone and then scales the term by
its running accuracy over chance (zero at 0.5, full at 0.65).

**The 1 h map result was one good draw of a noisy trajectory.** Resumed for
a second hour, the same arm benched pixel C2ST 0.617 [0.515, 0.709], SigLIP
0.822, edge p50 0.096, held-out loss at t = 0.1 0.0473. Nothing in the resume
was wrong (keys, optimizer and data order restore), and the learning rate is
constant. The trainer's own history shows the cause: tags' held-out loss at
t = 0.1 read 0.041 at step 13,294 and 0.073 at step 17,008 (`s9000`), and
the map arm's evals ran 0.0428, 0.0390, 0.0411, 0.0473. At LR 1e-4 with no
weight averaging the LoRA wanders, and detail swings with it, so every bench
here, `s9000`'s 0.663 included, scored one snapshot. The trainer now keeps an
EMA of the LoRA (0.9995, ~2,000 steps); evals, `best.pt` and the sampler
read it. The map arm restarts from its 1 h checkpoint with the EMA and
`ROT=0`, benched each hour, and it is the EMA trend, not one snapshot, that
decides whether more training pays.

**First EMA bench: SigLIP 0.572 [0.472, 0.675].** 30 min past the 1 h
checkpoint (`matched_x0_ema_s3600`), the averaged weights bench pixel C2ST
0.610 [0.509, 0.706], SigLIP 0.572, pref 3.39 (real 3.60), edge p50 0.127
(real 0.156), held-out loss at t = 0.1 0.0359 (from 0.0390). SigLIP's CI
now covers the real-vs-real floor's; pixel's overlaps the 1 h snapshot's
0.513, so the two are not told apart at n = 64. Requested dither is still
0.011. Training continues; the 2 h and 3 h EMA benches decide the trend.

**Second EMA bench: the averaged weights trade detail for flow loss.** Both
EMA stages ended in a CUDA OOM in the text encoder (the fp32 EMA joined it on
the card), so `s3600` and `s7200` are 30 and 60 min past the warm start.
At 60 min: pixel C2ST 0.590 [0.484, 0.688], SigLIP 0.625 [0.526, 0.720],
edge p50 0.106 (from 0.127; real 0.156), large-canvas foreground edge 0.127
against real 0.264, held-out loss at t = 0.1 0.0347 (from 0.0359). Held-out
loss keeps falling while detail falls with it, so at EDGE = 0.5 MSE wins
and more of this arm is not more of the result. The encoder now runs 4
captions at a time, and the next arms start from the 30 min EMA weights
with EDGE = 1.5, alone and with the gated critic (`scratchpad/chain_p.sh`).

**Tripling the detail weight moves the trainer's number and not the
samples'.** `EDGE = 1.5` for an hour from the 30 min EMA weights
(`matched_x0_e15`, no OOM) narrows held-out edge_gap -0.0110 -> -0.0098 at
an unchanged loss (t = 0.1 0.0349), and benches worse than its start on
every critic: pal pixel C2ST 0.682 [0.584, 0.778], SigLIP 0.617
[0.517, 0.715], pref 3.44, edge p50 0.102, large-canvas foreground edge
0.133 against real 0.264; dith 0.667 / 0.649 with dither 0.020. The detail
term grades one-step x0 at t < 0.5. A 50-step CFG trajectory through the
palette projection is not that x0, and it lands on the same smooth drawing
whatever the weight, so a bigger weight on the same term is not the lever.
The gated-critic arm runs next from the same start.

**The gated critic does not move the samples either.** `EDGE = 1.5` plus
the x0 patch critic for an hour from the same start (`matched_x0_e15adv`)
ends with the critic at chance (d_acc 0.508) and benches pal pixel C2ST
0.645 [0.549, 0.744], SigLIP 0.637 [0.541, 0.731], edge p50 0.109, held-out
loss at t = 0.1 0.0347: e15 within the interval. Two x0-space terms, two
nulls, so the next question was whether the network or the sampler loses
the detail.

**The ladder: the network draws the detail on a real's x_t.** `LADDER=1`
noises held-out reals to t and reads the one-step x0's edge share minus the
real's, on the 30 min EMA weights: -0.029 / -0.011 / -0.0048 / -0.0020 /
-0.0018 / -0.0009 at t = 0.5 / 0.3 / 0.2 / 0.1 / 0.05 / 0.02. The gap closes
towards t = 0, so capacity and low-t weighting are not the limit; the loss
lies between the network and the finished sample, in the sampler or in the
network's own (not a real's) x_t. At 4x one art pixel is a 4x4 block of
noise, so its SNR is 16x the nominal and its detail is decided at
t 0.2-0.5 - where the palette projection and guidance act. The literature
and the order of work are
[detail-without-a-fight](../../generation/detail-without-a-fight.md).

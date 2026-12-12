# Where the critics catch the h39 draws (probes/critic_tells.py, critic_words.py; CPU, 128 draws vs 128 held-out reals)

previous: [180. DUO: the scene LoRA against two live critics, trained while its hourly benches improve, part
2](02-180-duo-the-scene-lora-against-two-live-critics-tr.md) · part 3 of [180. DUO: the scene LoRA against two live
critics, trained while its hourly benches improve](../180-duo-two-live-critics.md) · next: [Frozen-critic run: 2.5 h of
full-strength pull against critics that never move
(scratchpad/frozen.sh)](04-frozen-critic-run-2-5-h-of-full-strength-pull-agai.md)

* **Not size.** Held-out>draw AUC by canvas-area tercile: sig 0.93/0.96/0.91, pix 0.95/0.94/0.93, full 0.93/0.90/0.90.
  Each tercile CI is about ±0.07; none stands out.
* **Colour count, somewhat.** Draw logit against its colour count: rho sig -0.41, pix -0.53, full -0.33 (the more
  colours a
  draw has, the more fake it reads). Quoted-text prompts are *less* detectable than the rest (sig -0.75 vs -1.07), so
  garbled text is not what the critics catch.
* **Not semantic.** A logistic probe on SigLIP's pooled 1152-d vector separates draws from reals at 5-fold AUC **0.533**
  (n 128+128, CI about ±0.08), and no top-8 PC passes 0.55. The critics reach 0.9 on patch tokens and pixels, so what
  they see is texture and pixel structure below what the pooled embedding carries. The nearest-word list for the
  mean-difference direction (stars/nebula draw-ward, river/shore real-ward) is the prompt set's content mix against
  the held-out reals, not a quality tell; do not read it as one.
* So the text-tower route cannot name the tells. The next view is spatial: the pix critic's per-crop scores against
  where in the image and what kind of pixel structure (edges, flats, dither) they sit on.

## Gradient faithfulness per critic, and why sig's is rough (probes/sig_gradient.py, 8 draws, CPU fp32, 2026-11-04)

Finite-difference check on finished draws: realised logit change of an L2 step along the plain gradient against the
linear
prediction. At L2 8: pix +2.3 realised / +4.9 predicted (all draws rise), full +3.0 / +12.2 (all rise), col +0.05 / +1.9
(direction right, nearly flat: a histogram critic), **sig +1.0 / +70.7 (1.5%), |grad| 12 against 0.7-2**. A random step
of
the same length lowers sig by 0.6, so the positive response is real. Sig is faithful only below L2 ~0.01.
Cause: pix and full train under R1 (`r1_pix`); sig has none, because its backbone is out of the graph in a critic step,
and
the controller has held it frozen at acc ~0.92 (> duo_acc hi 0.8), so it also never trained.
Smoothed-gradient (SmoothGrad) direction is more faithful (16%) but realises less per unit step (+0.55 vs +1.03): not a
fix.
Fix under test: `train.sig_cr` / `sig_cr_sigma`, a noise-consistency penalty on the sig head, applied also on skipped
steps
(`scratchpad/cr.sh`, h39 + 2.5 h, lambda 10, sigma 0.02, out `scratchpad/iris_scene_k2_duo_cr`). First steps: penalty
0.98 -> 0.09 in 7 steps, acc_sig 0.92 -> 0.88. Read: rerun sig_gradient.py on the new `crit_41.5h.pt`, held-out AUCs
(probes/critic_heldout.py), bench. The pure-flow arm was stopped at step ~10900 (1 h in) in favour of this; its last.pt
is
`scratchpad/iris_scene_k2_duo_flow`.

**sig_cr at 30 min (last.pt, 8 draws, same probe).** |grad| 12.2 -> 1.4; realised/predicted at L2 8 1.5% -> 2.7%, at L2
0.5 6% -> 12%;
every draw now rises at L2 >= 0.5 (75% before). The absolute response fell with it (+1.03 -> +0.40 at L2 8), so this is
a
smoother critic, not yet a more useful one. Penalty reached 0.002 at sigma 0.02: random noise is satisfied while the
gradient
direction is not constrained. Next if the arm's bench does not move: adversarial consistency (perturb along the critic's
own
gradient, FGSM-style, one backbone backward per critic step, chunks of 4 for the card).

## Playbook for the sig_cr arm's result (written before the result, 2026-11-04)

Read at the arm's end (149,400 s): `critic_heldout.py` on `crit_41.5h.pt` (h39: sig 0.920, pix 0.876, full 0.893),
draw +
`bench.py` / `dino_c2st.py` / `prompt_clip.py` against `s128_ctl39_retr_c3s6` (h39: DINO 0.900, siglip probe 0.713, R@1
0.484), `sig_gradient.py` on the new critic, held-out flow loss (h39 0.1516 at t=0.1), g_sig block means (`gmean.py`).

* **A, it helps** (sig AUC down >= 0.04 or DINO <= 0.88, flow loss <= 0.158): resume the same dir for +5 h with
  `sig_cr=10` (`scratchpad/cr.sh`, raise --hours), then try lambda 30. Flip `sig_cr` in duo6.toml once two benches
  agree.
* **B, smoother critic, nothing moves** (the likely one): (1) `scratchpad/cradv.sh`, same arm with `sig_cr_adv=true`
  (perturbation along the critic's own gradient, `Critics.sig_adv`); at equal L2 it moves the h39 logit by -0.1..+1.9
  where
  random noise moves it -0.3..-1.0, so it probes a different direction. Check `sig_gradient.py` first:
  realised/predicted
  at L2 8 should pass the 2.7% of random-noise sig_cr. (2) In parallel, `snap_efficacy.py gen LORA OUT 24 4` then
  `best_of_m.py`: picking the seed one critic likes best, does it raise the others? If cross-critic gain >= +0.5
  within-prompt SD, build the verdict route (best-of-M / preference loss, nothing through the snap or the jagged slope,
  which also drops pix's 85% snap loss); if <= +0.1 the critics disagree on "better" and that route is dead too.
* **C, worse** (flow loss > 0.158 at t=0.1, or bench/DINO worse than h39): set `sig_cr` back to 0, h39 stays the best
  checkpoint, go straight to the best-of-M probe.
In all three, h39 `last.pt` (`scratchpad/iris_scene_k2_duo_pal`) is the fallback and `./run-all.sh` follows the last
card job.

**Third perturbation, owner's idea (2026-11-04): `sig_cr_kind = "flip"`** (replaces the `sig_cr_adv` bool; kinds noise /
adv / flip).
A share of each image's pixels takes a random 4-neighbour's colour: on the palette and the grid, applied to reals and
fakes alike inside the penalty only (the real/fake loss stays on clean images), and the move the generator's snap makes.
On the h39 critic, flipping a share 0.03 / 0.1 changes 0.6-1.3% / 2-4% of pixels (most neighbours share the colour) and
moves
the sig logit by -0.1..-0.7: the critic is sensitive to exactly this. Arm: `scratchpad/crflip.sh` (sigma 0.05, lambda
10).
Not built: palette-colour jitter (a global move, the palette head's action); add it if flip helps.
Order for scenario B: flip first (cheapest, on-manifold), adv second.

### Augmentation plan (owner, 2026-11-04)

Audit of what exists: hflip of the flow target (0.5; `rot90` off), caption dropout 0.1 and `parts` KEEP-rate dropping
with
shuffled order, pix-critic crops (64px, rot90+flip), full-critic flip, reals snapped to `ncol_cap`. Nothing perturbs a
critic's input on the colour axis, and the sig critic sees one fixed view.

Built, off by default (`Critics.aug`, recipe `aug_flip`, `aug_shift`): applied to reals and fakes alike at the critic
step and in the generator's pull, in the graph (DiffAugment: the pull is the gradient through the move).
1. **neighbour flip** (`aug_flip`, share of pixels): on the palette and the grid.
2. **palette shift** (`aug_shift`, SD in [-1,1]): one per-channel offset for the whole image, so the palette keeps its
   size
   and its relations; col critic reads it as a histogram move, so keep it small (~0.02).

Not built, with the reason:
3. **flip on the flow target**: teaches the generator noisy pixels as truth; the critics are where it pays. Try only if
   1-2 help.
4. **grid-aligned crops / integer shifts for sig and full**: the pix critic has them; sig is a 384px resize of the
   whole, a shift moves little.
5. **palette permutation** (swap two colours everywhere): breaks colour words in the caption; only legal with colour
   words masked.
6. **cutout on a grid cell**: both sides, cheap; needs a fixed fill and measures as a tell on col. After 1-2.
7. **captions**: WordNet synonyms on nouns the `parts` vocabulary already holds (`nouns.head()`), and word-level masking
   inside `desc`/`view`. `parts` already drops whole parts; the open question is whether finer dropping moves R@1
   (0.484), so it is an arm of its own, bench by `prompt_clip`.

Yardstick for 1-2: held-out critic AUC should not rise (they are not tells) and the sig_gradient.py realised/predicted
at L2 8
(1.5% -> 4.8% with the noise penalty) should; bench DINO C2ST 0.900 and R@1 as the verdict. Arm: `--set
train.aug_flip=0.05`.

### sig_cr (noise, lambda 10) h39 -> h41.5: the bench and the held-out AUCs (2026-11-05)

128 draws, same prompts as h39. The owner reads the images as more detailed with more faithful dithering (blood drips on
the
serpent are what its caption asks for) and still distinguishable.

| | h39 | cr h41.5 |
|---|---|---|
| DINO C2ST AUC | 0.900 | 0.895 [0.857, 0.930] |
| SigLIP probe AUC | 0.713 | 0.767 |
| R@1 | 0.484 | 0.453 |
| held-out critic AUC sig / pix / full / col | 0.920 / 0.876 / 0.893 / 0.700 | **0.899** / 0.947 / 0.923 / 0.734 |

Reading: the penalty did what it was built for on the sig critic (0.920 -> 0.899 held-out, gradient 3x more faithful),
and
nothing else moved in the right direction: the pixel critics are *further* ahead (0.876 -> 0.947, 0.893 -> 0.923) and
the
external probes did not improve (DINO equal within its interval, SigLIP probe worse, R@1 -0.031 which is inside the
noise at
n=128). Critics that train 3 h longer against a generator that is not catching up score higher on their own judge, so
the
pix/full rise is not by itself a regression of the draws; the DINO C2ST, which no critic trains on, is flat. What the
arm
shows is that a smoother sig gradient is not the bottleneck for pix/full. Next: the aug arm (aug_flip 0.05) on top; if
pix
and full stay above 0.9 the question is why their gradient (50-90% faithful) does not pull the generator further.

### aug_flip 0.05 on cr h41.5 -> h44.5 (2026-11-05): worse on the external probes

| | h35-h39 band (ctl35..39) | cr h41.5 | + aug_flip, h44.5 |
|---|---|---|---|
| DINO C2ST AUC | 0.889-0.906 | 0.895 | 0.912 [0.876, 0.946] |
| SigLIP probe AUC | 0.713-0.791 | 0.767 | **0.830** |
| R@1 | 0.469-0.492 | 0.453 | **0.398** |
| held-out flow loss t=0.1 | | 0.1527 | 0.1510 (fell steadily) |

The band is five checkpoints of the same chain, so the cr arm is inside the noise and the aug arm is outside it on the
SigLIP
probe and R@1. Two readings: the augmentation does it, or three more hours of sig_cr compound. The matched control
(`scratchpad/ctl2.sh`: cr h41.5 -> 44.5, sig_cr 10, no aug) separates them. The aug arm was stopped at ~44.6h.

### Matched control for aug_flip: sig_cr 10 continued h41.5 -> h44.5, no augmentation (2026-11-05)

128 draws, same prompts. Noise band (ctl35-39): DINO 0.889-0.906, siglip probe 0.713-0.791, R@1 0.469-0.492.

| | cr h41.5 | control h44.5 | aug_flip 0.05 h44.5 |
|---|---|---|---|
| DINO C2ST AUC | 0.895 | 0.902 | 0.912 |
| siglip probe AUC | 0.767 | 0.789 | 0.830 |
| R@1 | 0.453 | 0.422 | 0.398 |
| held-out AUC sig / pix / full / col | 0.899 / 0.947 / 0.923 / - | 0.901 / 0.966 / 0.950 / 0.702 | 0.925 / 0.938 / 0.964 / 0.765 |

* Read: three more hours of sig_cr alone moved nothing outside the band on DINO and siglip (R@1 -0.03 is inside the
  n=128 noise),
  and the critics' held-out AUCs rose with training (pix 0.947 -> 0.966). The flip arm is worse than the control by
  siglip +0.04, R@1 -0.024, DINO +0.01: small and the CIs overlap, so "flip does not help" and not "flip hurts a lot".
* The prediction written before the result was wrong in one place: clean-input pix AUC did not rise under the flip
  (0.938 against the control's 0.966). The flip made the pixel critics weaker on clean inputs, not blind to stray pixels
  the way I argued; col (0.765 against 0.702) and sig (0.925 against 0.901) are the ones that got easier.
* Decision (owner, 2026-11-05): drop `aug_flip`; keep only a conservative `aug_shift` (0.02). Branch from the control's
  last.pt
  (the h41.5 full state was overwritten; only the EMA and critic files remain), with `sig_cr_kind="adv"`
  (`scratchpad/cradv2.sh`, out `iris_scene_k2_duo_adv2`, to 47.5 h). Two changes in one arm: read `aug_shift` from the
  held-out AUCs (should not rise) and adv from `sig_gradient.py` realised/predicted at L2 8 (noise penalty: 4.8%).

### adv2: adversarial sig consistency + aug_shift 0.02, control h44.5 -> h47.5 (2026-11-05)

`scratchpad/cradv2.sh` (branch of the control's last.pt, `sig_cr_kind="adv"`, `aug_shift=0.02`, no flip), 128 draws,
same prompts.

| | cr h41.5 | control h44.5 | adv2 h47.5 |
|---|---|---|---|
| DINO C2ST AUC | 0.895 | 0.902 | 0.915 [0.881, 0.947] |
| siglip probe AUC | 0.767 | 0.789 | 0.813 |
| R@1 | 0.453 | 0.422 | 0.398 |
| held-out AUC sig / pix / full / col | 0.899 / 0.947 / 0.923 / - | 0.901 / 0.966 / 0.950 / 0.702 | 0.918 / 0.949 / 0.944 / 0.735 |

* The sig critic moved into the controller's active band (acc_sig 0.65-0.77 where it sat frozen at 0.92), and held-out
  flow loss
  at t=0.1 was 0.1510 against the control's 0.1525; neither carried to the external probes.
* `sig_gradient.py` (scratchpad/snap.npz, 8 draws) on crit_47.5h: realised/predicted at L2 8 is **0.8%** (+0.044 /
  +5.6), at
  L2 2 6.7% (+0.094 / +1.4); |grad| 1.2. Noise sig_cr was 4.8% at L2 8. The adversarial penalty did not make the
  gradient more
  faithful, and the absolute response (+0.04..+0.09 per step) is tiny. pix is 39% at L2 8 (+2.35 / +6.0), full 36%.
* Across the three benches the probes drift the same way with time on this chain (siglip 0.767 -> 0.789 -> 0.813, R@1
  0.453 ->
  0.422 -> 0.398) and both arms with a critic augmentation sit at the bad end. n=128 intervals overlap, so the read is
  "no arm
  beat cr h41.5, and nothing says augmentation or the adversarial penalty helps", not a ranking.
* Verdict: sig-gradient smoothing by consistency penalties (noise, adv) and critic augmentation (flip, shift) are
  exhausted as a
  route to a usable sig gradient. Next: the verdict route in the playbook, `snap_efficacy.py gen LORA OUT 24 4` then
  `best_of_m.py` (cross-critic gain >= +0.5 within-prompt SD builds it, <= +0.1 kills it), which needs no gradient
  through the snap.
  adv2b keeps training to 52h until the card is needed for that probe.

## Best-of-M verdict probe on adv2 h47.5 (`probes/best_of_m.py`, 24 prompts x 4 seeds, 96 draws)

Picking the best of 4 seeds by one critic, then reading the other critics on the pick (logit change against a random
seed, in the *scored* critic's within-prompt SDs; within-prompt SD sig 0.15, pix 0.75, full 0.92, so a seed moves sig
least):

| picked by | sig | pix | full |
|---|---|---|---|
| sig | **+1.11** | +0.29 | +0.62 |
| pix | +0.28 | **+0.98** | +0.18 |
| full | +0.24 | +0.15 | **+1.17** |

Diagonal ~1 SD is just selection on its own score. Off-diagonal is the verdict: one cell (sig -> full +0.62) clears
the playbook's +0.5, the other five sit at +0.15..+0.29, between the +0.1 kill and the +0.5 build line. Read: the
critics rank seeds mostly independently, so best-of-M on one critic buys that critic and little else, and a
preference loss built from it would teach the generator one critic's tells. No build. n is 24 x 4, so a cell's
interval is wide; this reads "not clearly alive", not "dead".
Next: keep adv2c training to 52h (pipeline stays off) and look at the pull itself (why a frozen critic's loss does not
fall under it).

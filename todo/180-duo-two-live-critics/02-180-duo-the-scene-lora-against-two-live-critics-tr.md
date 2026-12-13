# 180. DUO: the scene LoRA against two live critics, trained while its hourly benches improve, part 2

previous: [180. DUO: the scene LoRA against two live critics, trained while its hourly benches
improve](01-180-duo-the-scene-lora-against-two-live-critics-tr.md) · part 2 of [180. DUO: the scene LoRA against two
live critics, trained while its hourly benches improve](../180-duo-two-live-critics.md) · next: [Where the critics catch
the h39 draws (probes/critic_tells.py, critic_words.py; CPU, 128 draws vs 128 held-out
reals)](03-where-the-critics-catch-the-h39-draws-probes-criti.md)

**Cutover to `pad.gen` (2026-11-04).** h33–36 train on `pad gen-train` + `gen-draw` (scratchpad/duo7.sh). Equivalence:
12 resumed steps' flow loss max |diff| 0.000496 old-vs-new against 0.000245 old-vs-old (step 0 identical); sampler
byte-identical on 35/35 (`w`) and 38/38 (`headllw`) prompts. From h33 the main draw is T_FIT 0.5 (h32's `w`) and the
head
draw uses lloyd (`headllw`). h32 arms: w pixel 0.498 / SigLIP 0.641 / DINO AUC 0.892; headllw 0.600 / 0.622 / 0.882;
head75 0.593 / 0.616 / 0.919; head1 0.748 / 0.647 / 0.944 — T_FIT 0.75 ≈ 0.5, 1.0 collapses. Speed: ~19 s/step, card at
92% / 198 W, same as the old trainer; GPU-bound, the CPU finish is ≤7% of a draw, so no overlap built.

**Hour 33, first on pad.gen (2026-11-04).** L main draw (T_FIT 0.5): pixel 0.490, SigLIP 0.635, DINO AUC 0.882, CLIP cos
0.2968 (draw − real −0.0101 [−0.0180, −0.0029]), R@1 0.516. h32 `w` was 0.498 / 0.641 / 0.892 / 0.2990: no change beyond
noise,
so the new path trains and draws as the old one did. Eval flow loss flat (0.04260 at 9533, 9625, 9717). Held-out eval
and
last.pt at 1800 s train-time worked; no OOM skips. Chain stops after LP h33 (scratchpad/duo.stop) to make card room for
the
flow-loss / palette-anchor arm (owner 2026-11-04): w_* x2 and x4 with pal_adv 4 (AdamW is scale-invariant, so that is
flow at 0.5x / 0.25x), new --out from L's h33 last.pt without its config key, watch pixel/SigLIP/DINO and CLIP cos.

### Hour 33 head draw + palette cover (2026-11-04)
Head draw `s128_pal_33h_retr_c3s6_head`: pixel 0.562, SigLIP 0.617, DINO AUC 0.879 [0.837, 0.917], CLIP cos 0.2974
(draw-real -0.0095), R@1 0.484. Main draw was 0.490 / 0.635 / 0.882 / 0.2968: the head is not better on DINO, worse on
pixel.
Palette head cover (`scratchpad/cover.py`, oklab x100, anchor's own formula): held-out 2.90 (n=64), train 2.90 (n=128).
It does not memorise palettes; the anchor pins one palette per caption, not overfitting.
Crispness (first formal number): share of pixels whose four neighbours all differ in colour, h33 main draw 0.0852 vs 128
reals 0.0806 (reals include dither). Speckle share is at the reals' level, so "stray pixels" is not a measurable excess
by this count; the DINO gap is something else (the draw's content/structure). Unique colours per draw: median 27.

### Hour 33 LP (parts captions) bench
`s128_parts_33h_retr_c3s6`: pixel 0.480, SigLIP 0.661, DINO AUC 0.914 [0.877, 0.946], CLIP cos 0.2977 (draw-real
-0.0092), R@1 0.531. Vs main h33 draw: pixel/SigLIP differences inside noise on the diff rows except DINO worse (0.914
vs 0.882); prompt following equal (cos diff +0.0008 [-0.0009, +0.0028]). Parts captions do not help the critics' scores
at h33.
Flow-loss arm (w_* x4, pal_adv 4) started ~04:30 from L's step 9717.

### Flow-loss arm (w_* x4 = flow x1/4, pal_adv 4), 7,200 s from L's step 9717, drawn at 126,008 s
`s128_flow4_35h_retr_c3s6`: pixel 0.641, SigLIP 0.666, DINO AUC 0.911 [0.876, 0.945], CLIP cos 0.2980, R@1 0.453.
Held-out flow loss at t=0.1 0.1524 -> 0.1651 (+8%), t=0.3 +7%.
Vs h33 main (0.490 / 0.635 / 0.882 / 0.2968 / R@1 0.516): pixel +0.106 [+0.042, +0.167] WORSE on the diff row; SigLIP,
DINO, prompt cos unchanged within noise; R@1 down 0.06.
Variety (`probes/diversity.py`, SigLIP pairwise cos distance of the 128 draws / of their 128 reals): h33 main 0.951, LP
0.955, h33 head 0.943, flow arm **0.917**. The weaker tether did not buy variety here; it lost some.
Confound: this arm has 2 h more training than h33 and pal_adv 4, so the control is L continued to 126,000 s under the
unchanged recipe (running next).

### Control: L continued to 126,000 s under the unchanged recipe (`s128_ctl35_retr_c3s6`)
pixel 0.554, SigLIP 0.601, DINO AUC 0.889 [0.849, 0.926], CLIP cos 0.2984 (draw-real -0.0085), R@1 0.492, variety ratio
0.919; held-out flow loss flat (t=0.1 0.1529).
Against the h33 draw the control's pixel is +0.084 [+0.034, +0.133] worse with NO recipe change, so the pixel bench
moves ~0.08 between two draws of the same run 2 h apart: that is the noise floor, and the flow arm's +0.106 is inside
it.
Flow arm vs control (same train time): pixel 0.641/0.554, SigLIP 0.666/0.601, DINO 0.911/0.889, R@1 0.453/0.492, variety
0.917/0.919, held-out flow +8%/0%. The weaker tether does not buy variety (equal) and is no better on any critic score;
it is slightly worse on three. Rejected at x1/4 flow.
Variety fell 0.951 -> 0.919 from h33 to h35 with the unchanged recipe, so continued training itself narrows the draws
(critic-driven), whatever the flow weight.

### Control h36 (`s128_ctl36_retr_c3s6`): the unchanged recipe is getting worse after h33
pixel 0.609, SigLIP 0.630, DINO AUC 0.906 [0.870, 0.938], cos 0.2979, R@1 0.492, variety 0.914.
Trend, same recipe, same 128 prompts: pixel 0.490 (h33) -> 0.554 (h35) -> 0.609 (h36); DINO 0.882 -> 0.889 -> 0.906;
variety 0.951 -> 0.919 -> 0.914; SigLIP 0.635 -> 0.601 -> 0.630 (flat). Each step is inside one bench's noise (pixel
~0.08) but all three move the same way, and h36 vs h33 on the diff row is pixel +0.078 [+0.026, +0.127]. Reading: past
h33 more of this recipe is not improving the draws; the critics are still learning (acc_pix ~0.8) and the generator is
chasing. h37 is running as the fourth point; duo.stop2 stops the chain after it. If h37 is also worse, the best
checkpoint is s33h.pt / s32h.pt and the next gain is not "more hours".

### Control h37: `s128_ctl37_retr_c3s6`
pixel 0.617, SigLIP 0.608, DINO AUC 0.892 [0.854, 0.929], cos 0.2979, R@1 0.484, variety 0.911. Fourth point: pixel
0.490/0.554/0.609/0.617 (h33/35/36/37) worse and flattening, SigLIP 0.635/0.601/0.630/0.608 flat, DINO
0.882/0.889/0.906/0.892 flat, variety 0.951/0.919/0.914/0.911 falling.

### Control h38 (unchanged recipe, 2026-11-04)

Pixel 0.599, SigLIP 0.611, DINO AUC 0.906 [0.872, 0.940], SigLIP-probe AUC 0.743, R@1 0.469 (cos 0.2977 vs reals
0.3069),
variety 0.917. Six checkpoints h33-h38 on one recipe: DINO 0.88-0.91, pixel 0.49-0.62, R@1 0.45-0.52, variety 0.95 ->
0.91.
Nothing moves past the noise (DINO CI +-0.04); more hours of this recipe are not buying the goal. h39/h40 are running as
the last test.

### Garbled text and prompt following: what was planned, what is next (2026-11-04)

Planned already: W_TXT hinge on SigLIP title cosine (0.3 since h14); caption-detail check (§ 14ko: contradictions are
~4.4% of
visits, caption cleaning ruled out); `captions="parts"` arm (R@1 -0.06, pixel worse); W_MAT raise (named next at h32,
never run);
TODO 182 OCR loss (not built, owner 2026-10-31: low priority); TODO 168 APG/rescale (saturation, not prompt).
Nothing targets glyph shape except 182. 16 of the 128 bench prompts (12.5%) quote a string.
Next, in order of cost: (1) `train.w_txt=1.0` from h38 to h40 (queued, `scratchpad/txt.sh`; CLIP B/32 R@1 is the
independent check);
(2) the same with `train.w_mat=1.0`; (3) 182's kill-gate: RapidOCR CER on the 16 lettered prompts' draws vs reals, on
CPU, before
any recogniser is trained; (4) Flow-GRPO/DPO-style preference updates only if (1)-(2) are flat.

**182's gate, first read (2026-11-04, `probes/ocr_cer.py`, h38 draws).** On the 16 prompts that quote a string,
RapidOCR's best-line
CER against the quoted text is 0.655 for the draws and 0.959 for the bench's "matched" reals; the reals are not the
images the
retrieved caption came from, so that second number says nothing about OCR on real lettering. No draw reads exactly
(<=0.1: 0/16);
the near ones are "happy lunar new year!" 0.33, "pepper" 0.33, "saving" 0.14. The glyphs are partly right, not noise.
Still open: the CER of
OCR on the *source* image of each retrieved caption, which is what 182's recogniser has to beat. 12.5% of prompts quote
text.

### Why the run has not improved for hours: the critics are fine, the pull does not move them (2026-11-04)

**1. The bench's SigLIP and pixel columns are blind, and the critics are the valid judge.** `probes/critic_heldout.py`
scores
crit_38h.pt's heads on the 128 held-out reals (`hold` keeps them out of training) against the h38 draws: **sig AUC
0.920, pix
0.876, full 0.893, col 0.700**. The bench's frozen probes read the same draws at SigLIP ~0.61 and pixel ~0.6. Those are
linear
probes on 128 vs 128 with cross-validation, and they under-read what a trained critic separates by ~0.3 AUC. "Near
parity on
SigLIP and pixel" was never true; the draws are easy to tell from reals by exactly the discriminators we train. Memory
is not
the reason: train-reals vs held-out reals AUC is 0.50 / 0.46 / 0.49 / 0.48, so the critics learned what a real looks
like.
**The metric that matches the goal is the held-out AUC of the live critics (target 0.5), alongside DINO.**

**2. The generator has not moved a critic in 38 hours.** Hourly means of the pull's own loss softplus(-logit), from the
training
log: g_sig 2.6 (h0) -> 2.5 (h12) -> 2.6 (h27) -> 2.5 (h38); g_pix 1.5-2.1 flat; g_full 1.6 -> 3.1 (worse); g_col
0.71-0.75 flat.
Training critic accuracy: acc_sig 0.85-0.96 since h9, and n_sig is 0 almost every step (the controller stops a critic
over 0.8),
so the SigLIP critic has been effectively frozen for 30 hours and the generator, pulled on it every second step, has not
fooled it once. A fixed discriminator that a generator cannot fool is not the critic outpacing it; it is a gradient that
does
not turn into a change in the draw. cos(pull, flow) is 0 +- 0.05 and cos(sig, pix) 0 +- 0.1, so the pulls are orthogonal
to each
other and to the data loss, not fighting them. Only ~90 G steps an hour (~3,400 in 38 h), one image each.

Candidate causes, in the order the next test splits them: (a) per-step pull direction is mostly noise at ~90 steps/h,
Adam's
step is the same size either way; (b) the straight-through `fin - nat` in `rollout` hands the critic's gradient to the
soft
x0, but palette snap, Potts and twins then undo most small changes, so the finished image the critic sees does not move;
(c) the two kept sampler calls (adt_k=2 of ~20) carry too little of the draw. Test: `scratchpad/pull.sh`, the pulls x30
(flow is ~3% of the gradient) from h38 for two hours, reading g_sig and the held-out critic AUC. If g_sig falls, the
weight was
the limit and the flow loss was in the way; if it still does not, the path (b)/(c) is broken and no weight will fix it.

### Control h39 bench (2026-11-04)

DINO C2ST AUC 0.900 [0.861, 0.935] (h38 0.906, CI about ±0.04, so no change); siglip probe AUC 0.713; R@1 0.484 against
0.539 for the
reals; prompt_clip draw - real -0.0080 [-0.0157, -0.0010]. One more hour of the control moved nothing outside its CI.

### Snap efficacy: does the critic's step survive the palette snap and finish? (2026-11-04)

`probes/snap_efficacy.py`, 24 draws of the 30x pull arm's step-10701 weights, h39 critics (CPU, fp32). A step of the
critic's
gradient is added to the pre-palette x0 (`sol.soft`) and re-snapped on the draw's own palette and re-finished; the
realised
logit change is compared with the linear one (|g|^2 step) and with the same step applied to the finished image with no
snap.
Step size is the largest pixel move, in the [-1, 1] range; the zero-step reconstruction matches the saved draw's logit
to
0.013 (sig) and 0.023 (pix).

| critic | step | predicted | no snap | through snap + finish | pixels changed |
|---|---|---|---|---|---|
| pix | 0.05 | +0.31 | +0.27 | +0.04 | 3% |
| pix | 0.20 | +1.26 | +1.16 | +0.08 | 6% |
| pix | 0.80 | +5.03 | +2.34 | +0.20 | 13% |
| sig | 0.05 | +3.63 | -0.13 | +0.08 | 4% |
| sig | 0.20 | +14.5 | +0.19 | +0.06 | 10% |
| sig | 0.80 | +58.1 | +0.40 | -0.29 | 23% |

* **pix:** the gradient is a good local predictor (87-93% realised, every draw improves, without the snap) and the snap
  and finish keep 4-14% of it. The straight-through gradient addresses a continuous image, the deploy image is piecewise
  constant, and only the 3-13% of pixels that cross a palette boundary move at all. This is a cause of the flat pull.
* **sig:** its gradient does not predict its own logit even with no snap (3.6 predicted, -0.13 realised). The snap is
  not
  the main loss there; the critic is non-linear at this scale and its step direction is the problem.
* n = 24 draws, one critic checkpoint, one step grid; no CIs. "Share of draws that improved" is in the script's output.
* Retraction: the earlier "flat for 38 hours" is wrong. The bench DINO C2ST AUC fell from 0.953 (h25) to about 0.89
  (h27)
  and has been inside its CI (0.88-0.91) since, about 12 hours. The run improved a great deal on base Iris.

Next: a relaxed (softmax over the palette) snap for training only, behind a recipe field, so the pull is a gradient on
which
palette colour a pixel takes.

**Relaxed snap, measured and rejected (2026-11-04).** The same probe, with the step taken along the gradient through a
softmax-over-the-palette snap (tau 0.0005 / 0.002 / 0.008) instead of the identity. At an equal share of pixels changed
it
realises the same logit: pix +0.082 at 6.5% of pixels (tau 0.0005, step 0.8) against +0.082 at 6.2% (straight-through,
step
0.2); sig +0.10 to +0.15 against +0.06 to +0.08, inside what 24 draws can tell apart. The realised fractions of the
*predicted* gain look better only because the relaxed Jacobian predicts less. Not built; `solver.relaxed` was removed
again.

What the pair of measurements says: the pull can only act on a palette image by flipping pixels, 3-13% of them at the
step
sizes tried, and a flip is worth little. The no-snap gain (87-93% of linear on pix) is a nudge to every pixel, which a
quantised image cannot express. So the lever is not the snap's gradient. It is how much structural change the generator
is
pushed to make per update, which is the weight on the pull and the number of G steps averaged per update (the 30x arm
and the
accumulation arm), and for sig a critic whose gradient predicts its own logit.

### The 30x pull arm: a heavier pull makes the generator worse (2026-11-04)

h38 weights, flow x 1/30 against the pulls (`scratchpad/pull.sh`), 10617 -> 10923 steps, about 3 h, 57+ G lines.
Stopped.

| | step 10618-10701 | step 10871-10923 | control h38 -> h39 |
|---|---|---|---|
| held-out flow loss, t 0.1 | 0.1516 | 0.1594 (+5%) | 0.1520 -> 0.1516 |
| held-out flow loss, t 0.5 | 0.0426 | 0.0445 (+4.5%) | 0.0424 -> 0.0423 |
| critic acc on draws sig / pix / full | 0.82 / 0.77 / 0.85 | 0.96 / 0.996 / 0.999 | flat near 0.9 |

The pull loss itself (g_sig / g_pix / g_full, 20-line means) did not fall: g_sig 3.4, 2.9, 4.8; g_pix 1.8, 1.6, 2.3;
g_full 3.6,
2.2, 1.6 (single-draw values, SE about 1). So "the weight is too low" is rejected: 30x makes the draws more detectable
and the
model worse at the flow loss. Read with the snap measurement above: the pull's per-update direction is noisy and moves
few
pixels, so more weight is more random drift, not more fooling.

Next: measure transfer directly (one pull step on draw A, logit change on draws B), then average more G steps per
update.

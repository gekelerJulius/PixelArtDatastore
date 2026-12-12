# 174. The small student: shape C, distilled from Iris, then the corpus

* **Status quo** - Iris-3B + the scene LoRA (`iris_scene_k2_tmu1`) is the
  best generator: pixel AUC 0.69, SigLIP 0.92, recall 0.61 on `scene128`.
  It costs 70-105x the student per native pixel (§ 14kc). Shape C (97M, patch-8 + DeCo pixel
  decoder, per-token Qwen3-Embedding text, TREAD, Muon, REPA on DINOv3-B;
  [student-architecture](../docs/generation/student-architecture.md)) is
  pretraining on the 1.36M-row corpus. Its best release so far is g15_r, a 1,800 s sqrt cooldown off the 15 h trunk with
  the pref mix: pixel_ens 0.682 raw and 0.529 through deploy's palette finish (`probes/student_pal.py`) on `scene128`,
  SigLIP 0.996-1.000, so SigLIP (object coherence) is the whole gap
  ([student-recipe-review](../docs/generation/student-recipe-review.md), the 1 h gate section).
* **Improvement** - a small model that beats Iris tmu1 on `BENCH=scratchpad/scene128
  probes/bench.py`: pixel AUC and SigLIP KID lower (Iris tmu1 0.06, w2_r 0.16), recall not lower. The SigLIP AUC is
  saturated at 0.996-1.000 for every student arm and is no longer a yardstick. The recipe is WSD-S: 3 h at the peak LR,
  then
  a 1,800 s sqrt pref-mix cooldown as the release, and the next cycle resumes from the release
  (`scratchpad/chain_wsds.sh`, `scratchpad/release.env`, `REWARM_S`). Each release is benched paired against the
  last and against `cool_r`. If the gate shows the trunk stalled at 2e-4, the peak steps down per cycle. A falling
  trend is the cue to go back to a constant trunk with branches, and
  a stalled trend is the cue for the next lever: DMD2 + GAN, or Iris KD at high t.
* **Code ready** - yes for the trunk and releases, and for ADT-style adversarial post-training (`ADV=1`,
  `scratchpad/chain_adv.sh`: deploy-path samples, frozen DINOv3 critic, flow loss kept). DMD2 with Iris-LoRA as the real
  score is `DMD=1` (`scratchpad/chain_dmd.sh`): backward-simulated deploy samples, a fake-score copy at 5 updates per
  generator one, the flow loss kept.
* **Time** - about 4 h of card per release cycle, ten cycles running; the gate passed the 1,800 s release (g15_r 0.682,
  ties `cool_r`) and showed the 2e-4 trunk stalled, so the peak is 1e-4 from cycle 2 (2026-10-25). Cycle 1 at 2e-4
  (w1_r) tied on scenes (+0.029 [-0.007, +0.063]) and gained on pref128 (-0.050). Cycle 2 at 1e-4 (w2_r) tied again
  (-0.005 [-0.039, +0.030] vs w1_r), so the trunk has stalled on the bench (2026-10-26): the chain is paused.
  Autoguidance did not help (SigLIP 1.000 in every arm). 1 h of ADV off w2 at a plain weight of 0.1 collapsed the
  16-step samples to stripes (pixel_ens 0.999): DINOv3's gradient is about 960x the flow loss's. A gradient-norm ratio
  of 0.1 (adv2) and normalised heads (adv3) still degrade to 0.92 against w2_16's 0.77, and the ADV_W=0 control is 0.80,
  so the frozen-DINOv3 GAN is ruled out (student-recipe-review.md). DMD2 fits (0.83 s/step). dmd1 (Iris tmu1 at CFG 3 as
  the real score) tied on the critics (+0.055 [-0.006, +0.116]) but oversaturated the samples and cut recall; dmd2 (DDO
  LoRA, CFG 1.5) tied too. **But the SigLIP AUC is saturated, and KID (`probes/semgap.py`, now a bench column) shows the
  trunk never stalled.** KID went 0.24 at 8 h -> 0.21 -> 0.18 -> 0.16 at w2 (-0.052 [-0.067, -0.035] vs g15_r), against
  Iris tmu1's 0.06 and DDO's 0.03. DMD made it worse (0.25-0.26), so DMD is closed. dmd3 was stopped unfinished
  (2026-10-26). An audit fixed two bugs: the flip shifted pictures off RoPE's origin, and the sampler's last step
  stopped short of x below t 0.05. Each release is now benched on the deploy path as well (16 steps + palette finish,
  `w<i>_dep`), and `--diff` pairs the named stats and R@1. Through the finish, CFG 4.5 ties every column and leans
  better on KID and R@1, while CFG 6 wins KID but worsens the named stats, so deploy uses 4.5. REG (one cycle with
  `REG=1` off the w2 release, reg3_r) was worse: KID +0.032 [+0.015, +0.049] vs w2_r, precision 0.59 against 0.75, so it
  is dropped. The clamp fix ties (w2_r2, -0.003 KID). The chain was stopped before w3 (owner) and resumed the same day
  (`./gpu-job.sh chain-w3 env PYTHONPATH=. I0=3 S=81000 prev=w2_r sh scratchpad/chain_wsds.sh`; the bench scripts need
  `PYTHONPATH=.`, without it the deploy bench died on `import pad`). The finish's Potts weight is 0.024 (it ties, and it
  matches the reals' speckle).

**Plan from 2026-10-26 (owner).** Generation time is not a constraint up to 10 min per image, and the student stays the
main line until every option for it is exhausted: it trains far faster than Iris and fits bigger batches, so it is where
we find out what works. Iris+DDO is the teacher and the reference. On the deploy path, 16 steps cost w2 +0.038 [+0.024,
+0.051] KID against 50 (w2_dep 0.199 vs w2_pal 0.16), so deploy moves to 50+ steps. In order: (1) w3 is the chain's
stall test. (2) Iris KD at high t. KD caps out at the teacher, so it is there to get the student close enough to the
reals for (3): methods judged against real images (DDO, which took Iris 0.06 -> 0.03; ADT; DMD2 with a GAN). ADV and DMD
failed only because the critic separated everything within 100 steps. (4) Inference-time compute: more steps, higher
CFG, and best-of-N picked by a judge that is not one of the bench's critics. (5) The corpus.

**The time budget, researched (2026-10-26, [time-budget](../docs/generation/time-budget.md)).** The budget is about 100x
the student's estimated 5-6 s per 512² image. It does not make a bigger student pay: by DiT scaling laws, our ~1.2e18
FLOPs is compute-optimal near 17M, so the student is short of data, not parameters. Nor can it close a gap that is in
every seed. What it opens: (a) free draw levers, benched on w3 the day it lands: steps 50/100/200, CFG 3/4.5/6, Restart
sampling, and laying out at half size then finishing at the native size, which aims at the gap growing with size. (b)
Ideas held back for deploy cost: draw-time discriminator guidance or DiffRS on noisy x_t, PixelDiT2 grounding with the
next retrain, and noise-band experts (eDiff-I), drawn via `student_swap.py`'s HI+LO@TAU. Order: w3 sweep -> the gate
(Iris draws to tau, the student finishes) -> Iris KD as a high-t expert -> noisy-x_t discriminator (guidance, then
SiDA-style small-weight term) -> corpus -> search with a judge disjoint from the bench.

**Time budget sharpened (owner, 2026-10-26).** 10 min/image is the hard cap. The ideal is **about 1 minute or less**,
and quality per hour of training is the main axis. Each draw lever must earn its cost: deploy at the cheapest setting
on the flat part of the curve. Best-of-N is limited to N of a few (docs/generation/time-budget.md).

**w3 landed and the chain stalled (2026-10-26).** w3_r vs w2_r2 KID +0.013 [-0.000, +0.031], with the pixel critic
-0.033 [-0.074, +0.010]. Cycling stops, and w3 (`student/w3/last.pt`) is the base for the next levers. The draw
sweep (CFG 4.5/6, 100 steps, palette finish, with seconds per image) is running as `sweep-w3`.

**Draw sweep and the Iris gate (2026-10-26, time-budget.md).** The draw takes 1.18 s per image. CFG 4.5/6, 100
steps and the two-stage draw are all flat on KID and worse on the pixel critic. The deploy path is 50 steps, CFG 3,
plus the palette finish. The gate passed: Iris DDO's draws, renoised to t 0.6 and finished by w3, score KID 0.049
against w3's 0.172 and Iris's 0.033, and R@1 0.91 against 0.48. Running now: `gate-kd`, a guided DDO-Iris KD
cache (3,072 images, t >= 0.6), then 1 h high-t experts off w3, with KD and without it as the control.

**Iris KD expert gate (2026-10-26, time-budget.md).** hi_kd beats its reals-only control by KID -0.014 [-0.030,
-0.002], about 11% of the hybrid's headroom. But the 1 h high-t fine-tune itself costs about as much (control vs
w3: pixel +0.079, KID +0.011), so hi_kd lands at w3. The cache is not scaled (17-29 h for that slope). Next: DDO on
the student, with frozen w3 as the reference and a pool of its own CFG 1 samples (`DDO=dir`).

**DDO and the text encoder (2026-10-27, time-budget.md).** ddo1 (full-t DDO off w3) tied on KID and R@1 and cost the
pixel critic +0.108 [+0.069, +0.149]; its likelihood ratio separates w3's draws best at low t (AUC 0.97 at t 0.1,
0.63 at 0.9). Running: `ddo_hi` (the same round at t >= 0.6, drawn over w3). The text probe found the student's
0.6B features carry half the 4B's caption -> image information (R@1 0.146 vs 0.328 at equal width), so the encoder
is a bottleneck for prompt following: `gate-enc` (150k rows re-cached through the 4B, two 1.5 h arms from w3 with the
text layer reset, 0.6B control) is queued behind ddo_hi.

**ddo_hi ties hi_re (2026-10-27, time-budget.md).** KID +0.001 [-0.016, +0.015] and R@1 -0.055 [-0.141, +0.031]
against the reals-only high-t expert. d_fake sat at -5 to -11, so the fake term was flat and the run was hi_re by
another name. Fixed-pool DDO is closed on the student. The pool is the cause: fixed fakes can be memorised, and they
never get harder. Next on this line: online rounds (`DDO_ROUND_S`, the reference and pool refreshed from the current
net every few minutes) with an ADA-style tau controller (`DDO_P`), after `gate-enc`.

**Encoder gate: the 4B ties (2026-10-27, time-budget.md).** In the net, enc_iris vs enc_q06 is +0.000 [-0.006, +0.005]
cos (the new `bench --diff` column) and KID -0.011 [-0.028, +0.008]. Iris's layout buys +0.057 cos on the same scale.
The full 4B re-cache is not booked. The layout gap is in the high-t trajectory, not in the caption read. Running now:
`ddo-on`, online DDO rounds with the tau controller.

**Online DDO + tau controller: runs away (2026-10-27, time-budget.md).** tau went 1e-3 → 7.6e3 (all t) and → 2.9e2
(t ≥ 0.6) inside round 0, with d near -3 on the reals too: the net raised its own error to match. The critic is the
generator, so "too strong" is a scale it grows for free. DDO is closed. Next: a separate discriminator on noisy x_t
(`probes/dg_gate.py`, the kill-gate for DG/DiffRS).

**Discriminator guidance: closed (2026-10-27, time-budget.md).** The heads (`probes/dg.py`, w3 block 12, AUC 0.81-0.94)
steer only in the t ≥ 0.6 band: pixel_ens -0.156 against w3_r, but KID +0.039, recall 0.17 → 0.09 and R@1 -0.10.
Through the palette finish the pixel gain is gone (+0.008 [-0.065, +0.080] vs w3_pal), and the costs remain. The head
reads texture, not layout. DiffRS and the SiDA term on the same head are closed with it.

**Gradient noise scale (2026-10-27, time-budget.md).** At w3, B = tr(Σ)/|G|² is 3 batches at t 0.1 and about 100 at
t ≥ 0.85, in batches of 8k tokens. The layout is learned at 1-4% signal per step. Guided Iris targets cut the high-t B
from 59 to 1.9, but redrawing hi_kd and hi_re at CFG 1 and 1.5 still ties them (KID ±0.02). The extra |G| was the
guidance gap, which the draw's CFG already supplies. ACCUM is in, and it buys nothing on one saturated card. Running
now: GNS with an unguided (posterior-mean) Iris cache, `scratchpad/kd_unguided.sh`.

**Unguided KD and the capacity gate (2026-10-27, time-budget.md).** A CFG 1 Iris target cuts the high-t noise scale
only 2.3x, its pull is mostly Iris's own bias, and a corpus cache would take 290 h, so it is not booked. w3 grown to
24 blocks (`probes/grow.py`) cut high-t held-out L_S 0.8-1.6% in 1 h, where the 12-block hi_re cut 0.2%. It still tied
hi_re on KID (+0.003 ±0.012) and lost R@1 (-0.10). High-t MSE does not rank layouts. The pipeline is back up.

**A pretrained layout stage (2026-10-27, time-budget.md).** SANA-0.6B, untuned, lays out scene128 in 0.70 s, and w3
finishes from t 0.6 (`probes/layout_gate.py`). Against w3_r that is R@1 0.484 → 0.914 and KID 0.172 → 0.082, with R@1
tying Iris's hybrid. The pixel critic finds SANA's stock look (0.854 against 0.631), so `probes/sana_ft.py` LoRA-tunes
SANA on the corpus, on an integer NEAREST canvas that the draw shares. It runs at 0.55 it/s (~4.4 img/s, card at 100%).
Yardstick: sana_ft + w3 finish must reach pixel ≤ 0.70 at KID ≤ 0.08 and R@1 ≥ 0.85. At 2 h of LoRA, w3 from t 0.6 plus
the palette finish is pixel 0.620, KID 0.105, R@1 0.891,
and at 4 h 0.553 / 0.102 / 0.875 - two of three, KID the one left; training continues and is re-benched every ~2 h.

**SANA's look stage, gate 2 and D (2026-10-27, [paradigm](../docs/generation/paradigm.md)).** The LoRA paused at
4 h. A CE-trained palette renderer on its x0 failed gate 2 (pixel 0.719 against the bar's 0.553, KID tied). SigLIP
reads lost fine detail, and SANA's VAE round trip already carries it (palette-exact, 0.827; § 14kl), so no finish
can pass that critic. `probes/pix_adv.py` now trains the renderer and a palette head against both critics on
scene pairs. Its kill rule is in paradigm.md's gates.

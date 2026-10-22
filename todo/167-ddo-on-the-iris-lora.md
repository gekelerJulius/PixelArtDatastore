## 167. DDO: train the LoRA on its own samples, with MSE as the discriminator

* **Status quo** - the LoRA's x0 reaches its real's edge share as t -> 0 on
  real inputs (chain-r's ladder, gap -0.0009 at t = 0.02), yet its samples
  have 65-70% of the reals' detail and bench at pixel 0.610 / SigLIP 0.572
  (EMA30, § 14jx). Every loss so far graded the one-step x0 on real
  inputs, where nothing is wrong. None saw a sample.
* **Improvement** - Direct Discriminative Optimization (Zheng et al., ICML
  2025, arXiv 2503.01103). The discriminator is the likelihood ratio of the
  trainable LoRA against a frozen copy, read off their flow losses. With
  Δ = -(‖v_θ - v‖² - ‖v_ref - v‖²) on the same x_t, the loss is
  -log σ(βΔ) on reals and -α log(1 - σ(βΔ)) on the reference's own
  samples. Its optimum is p_data and its only term is MSE, so detail
  is what it removes from the samples' side, with no fight
  (docs/generation/detail-without-a-fight.md). Yardstick: pixel and SigLIP
  C2ST below EMA30's 0.610 / 0.572 with edge density up, on the best
  sampler from TODO 160's sweep.
* **Code ready** - partial. The trainer is `probes/iris_caption.py` and the
  adapter swap is `iris_palsample.py`'s AG. Missing: a guidance-free
  sample set from EMA30 (`ARMS=snap CFG=1`, saved with captions) and a
  `DDO=1` branch in the training step.
* **Time** - kill-gate ~2 h of card: 512 samples (~50 min), 1 h at
  α = 4, β = 0.05, one bench. Then an α/β grid and self-play rounds
  (fresh samples each round, each well under the LoRA's training time).

**Read 2026-10-22: round 1 passes on structure.** One hour at alpha 4, tau 1e-3,
stable (held-out flow loss at or below step 0's for t 0.1-0.5). Large-canvas fg edge went from 0.182
to 0.245 (real 0.264), background share from 0.37 to 0.30 (real 0.28), and small canvases went
from over-detailed 0.277 to 0.253 (real 0.240). Pixel 0.674 [0.579, 0.765] and SigLIP 0.533
[0.428, 0.637] are both inside the n = 64 CIs of EMA30's 0.610 / 0.572. Prompt R@1 holds at
0.953. Self-play round 2 (`scratchpad/chain_ddo2.sh`, chain-u) is running; the numbers are in
docs/generation/detail-without-a-fight.md.

**2026-10-22, from the paper's appendix (docs/generation/past-ddo.md).** Two checks of about 15 min
each come before any round 3. First, the paper draws 50k fakes per round and we draw 512. Round 2's
d_fake sat at -11 to -16, so compute d on fakes held out of training: near 0 means the rounds learn
the sample set, and the fix is 1024-2048 fakes. Second, the paper disables mixed precision for
DDO, and we run bf16 at tau 1e-3. Compare the same batch's Delta in bf16 and fp32. If the noise is
0.3 tau or more, the reference forward and the loss move to fp32. Every round from now on is scored
raw and at chroma x0.8 (TODO 168), with PRDC recall as the collapse watch.

### Round 2 and the hygiene check (2026-10-22)

Round 2 is no better than round 1: at CFG 3 x0.8 the pixel critic reads 0.524 and SigLIP
0.527, against round 1's 0.467 / 0.500. Large-canvas edge fell to 0.167. W stays round 1.
ddo_check found no memorisation: held-out fakes carry d -4.11 against trained fakes' -4.73.
Reals sit at -0.15, just below round 1. Live d_fake was -12, so at tau 1e-3 the fake term
had saturated and round 2 was MSE on reals. chain-w re-runs it at DDO_TAU 5e-3, with the
same fakes and the same WARM (docs/generation/past-ddo.md).

bf16 is not the problem. On the 32 smallest rows (8 per set, t 0.5) the fp32 pass on the idle
cores moves d by 0.05 at the median and 0.17 at most, against |d| 0.41 on the same rows and the
fakes' 4.7. Every sign agrees. That is a sixth of the 0.3 bar, and at tau 5e-3 it shrinks five
times further. Rounds stay in bf16 (`probes/ddo_check.py`).

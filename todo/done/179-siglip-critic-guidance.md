## 179. Critic guidance in SigLIP's own space, along the trajectory

* **Result (2026-10-30)** - closed (moonshots.md § SigLIP-critic guidance): step 0.03 is SigLIP -0.017
  [-0.032, -0.004] with DINO flat (0.962); step 0.1 is SigLIP +0.025, named +0.037 [+0.012, +0.063] and DINO
  0.993 - the push survives the snap only once it draws an adversarial texture.
* **Status quo** - every training lever on the Iris LoRA sits in one noise band on the retrieval bench
  (deploy ddo 0.623 / 0.768, rank 64 0.641 / 0.734, rank 128 0.653 / 0.797, PREF >= 3.5 0.577 / 0.775;
  moonshots.md), and best-of-4 by SigLIP's own head reaches only 0.754 from 0.820 (past-ddo.md § (c)), so
  the gap sits in every seed. DINOv2-S separates deploy's retrieval draws at 0.965 [0.944, 0.981].
* **Improvement** - push x0's native block image up a logistic real/fake head on SigLIP2 vectors (fitted on
  bench-banned reals and fakes) for t in 0.3-0.9, one normalised step per solver call. Yardstick: bench
  SigLIP 0.05 under `s128_ddo_retr_c3s6` (paired) at held pixel, *and* DINO's AUC down too - a SigLIP-only
  gain with DINO flat is the head being gamed, not the drawing changing.
* **Code ready** - yes: `probes/iris_palsample.py GUIDE=<step> GUIDE_T GUIDE_HEAD`, `probes/siglip_head.py`,
  `probes/dino_c2st.py` (BENCH env), driver `scratchpad/sguide.sh` (GUIDE 0.03 and 0.01).
* **Time** - ~2.5 h of card: 200 fakes, head, two 128-draw arms.

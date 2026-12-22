# § 14kj. DDO's discriminator rejects the model's own samples, so its rounds stop paying (2026-10-24)

Run: `probes/ddo_diag.py` (`scratchpad/chain_ddodiag.sh`, about 8 minutes of card). It compares scene DDO r1's
EMA (`scratchpad/iris_scene_k2_ddo/last.pt`, § 14kh) with its frozen reference, tmu1. The score is
d = (err_ref - err) / 1e-3 on one shared x_t per (image, t). It is read on 48 images from each of three sets:

* the trainer's held-out eval rows;
* the 512 snapped, guidance-free tmu1 fakes that r1 trained against (`scratchpad/ddo_scene`);
* r1's own snapped, guidance-free samples (`scratchpad/ddo_scene2`, round 2's fakes).

Brackets are bootstrap 95% intervals over the images.

| d, r1 against tmu1 | t 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 | mean over t |
|---|---|---|---|---|---|---|---|---|
| held-out reals | 0.3 | 0.6 | **0.8** [0.3, 1.4] | **0.9** [0.6, 1.5] | **1.1** [0.3, 2.5] | 0.2 | -0.4 | 0.51 [-0.20, 1.61] |
| fakes it trained on | -15.3 | -11.8 | -12.7 | -13.8 | -11.8 | -6.5 | -5.4 | **-11.0** [-12.2, -10.0] |
| its own samples | -5.2 | -1.6 | -0.7 | -1.2 | -2.3 | -2.0 | -2.3 | **-2.17** [-2.50, -1.80] |

**Why it was asked.** Both scene rounds separated their fakes within about 300 steps. The training log has
d_fake at -0.6 at step 50, -2.2 at step 96, and -18 by step 323. After that it sat at a median of -6 to -7.6.
At that level the fake term's gradient weight, alpha times sigma(d), is 0.002-0.01. Round 2 bought nothing
(§ 14kh). The question was why a loss that grades the model's own samples stops grading them.

**Reading.**

* **The real side is fine.** The weights that are deployed (the EMA) are neutral to slightly better than the
  reference on held-out reals, and significantly better at t 0.2-0.5. The training log's negative d_real
  (median -1.3 in r1, -1.6 in r2) was the raw weights read on one noise draw each.
* **The trained fakes are separated at every noise level.** They score -11 overall, -5.4 even at t 0.9, so the
  cue is not only fine texture.
* **The decisive row is the third one.** If d were the log-ratio of the two densities the sampler draws from,
  its mean over r1's own samples would be KL(p_r1 || p_tmu1), which is at least 0. It is -2.17 and negative at
  every t. So the discriminator that DDO trained is not reading the distribution the sampler follows. Its
  gradient lowers the likelihood of a region that the guidance-free ODE plus the `snap` projection keep
  producing anyway.

The likeliest cue is the projection itself. The fakes are the `snap` arm: a block median, then a k-means to N
colours, which quantises a smooth field into contours (§ 14ki's worms). Every snapped sample carries that
signature, r1's own included, and nothing that changes the flow's prediction can remove it from the next
sample. Two further reasons the fake term cannot keep paying:

* the set is fixed and small (512 fakes, each seen about 6 times in the hour);
* the fakes are drawn at CFG 1, while deploy runs CFG 3-4.5 (§ 14kk), so what the bench scores is never what
  DDO is shown.

**What it changes.** More DDO rounds of the same shape are closed; § 14kh already found round 2 worse on every
column. A next DDO would need fakes that the sampler cannot project away from: the unsnapped x0 at the deploy
guidance, regenerated online rather than drawn once. That costs 15-40 s of sampling per fake against a 1.2 s
step, so it is a different budget. It is not queued. The scene effort goes to guidance (§ 14kk) and to the
student's adversarial stage, where the critic is an explicit network trained on the actual output.

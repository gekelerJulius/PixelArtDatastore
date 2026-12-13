# Paper ledger: what each idea is, what carries over, what we tried, and what happened

[README.md](README.md) is the list of PDFs. This file is the judgement. For every paper that bears on the
generator, it records:
* the one idea we would take from it;
* how that idea maps onto our case: pixel art, a 3B pixel-space model on one 12 GB card, critics that already win,
  and a palette snap at the end;
* whether we ran it, and where;
* what happened and why.

It is meant to answer "has this been tried, and is it worth trying again?" in one grep. The current wall these
rows are read against is [docs/generation/the-wall.md](../docs/generation/the-wall.md).

The "Retry?" column uses four values:
* **open**: untried, and it changes something the wall depends on;
* **closed**: tried, failed for a reason that still holds;
* **done**: it is in the recipe;
* **cond.**: only if a named precondition changes.

## Getting a critic's or reward's knowledge into the weights (the wall)

| arXiv | Idea | Carries to us | Tried here | Result and why | Retry? |
|---|---|---|---|---|---|
| 2503.01103 DDO | likelihood ratio to a reference model *is* a discriminator; GAN loss without a critic net | self-play on the Iris LoRA | past-ddo.md, todo/167 | round 1 gained, round 2 saturated: fakes stay separable, d_fake -5 to -13 at any tau, so it reduces to MSE | closed |
| 2504.11423 ADT | adversarial tuning on the sampler's rollouts, frozen-backbone critic | DINOv2 critic on Iris rollouts | todo/170 (b) | 2 h flat; batch-1 online critic never passed 0.61 accuracy | closed |
| 2211.17091 / 2503.16117 DG | add grad log d(x_t) of a real-vs-fake classifier to every solver step | noisy-state DG on deploy's sampler | todo/185 | caption-agnostic pooled head dropped the prompt; gradient shape bad | cond. (O3's critic) |
| 2606.19162 DRL | a linear head on frozen features as the reward, fitted on training reals | the frozen SigLIP head | todo/186 | head ranks well (best-of-16 works), but its input gradient is adversarial: 86% finer than 4x4 | closed as gradient; open as ranker |
| 2605.11480 EAM / 2409.08861 adjoint matching | reward fine-tuning by a closed-form adjoint, no backprop through the sampler | EAM on student and Iris | todo/186 | r rises, bench flat or worse; the reward's gradient is the problem, not the solver. Turbo (no CFG, 4 calls) fixes EAM's cost and guidance plumbing, not that, and its velocity is trained only at 4 sigmas, so EAM's regression at arbitrary t sits off what Turbo's sampler reads; TDM-R1 is the few-step form | closed while the reward is a pixel classifier; cond. as O3's carrier |
| (our DUO) | two live critics, straight-through the snap, on the LoRA | Iris DUO 56 h; student DUO | todo/180, todo/183, todo/189 | 18 h of gains, then a stall. Four cuts make the pull a surrogate, and v3 shows the clean pull is a drift | closed in this form |
| 2509.16117 DiffusionNFT | online RL through the forward process: reward-weighted flow loss on own samples, with positives and negatives | not run | - | a denoising-loss RL; TDM-R1 and LaSRO report blur on few-step models | cond. (many-step Iris only) |
| 2505.05470 Flow-GRPO / 2509.06942 | GRPO on an SDE-ified flow sampler | not run | - | needs many stochastic steps; RTDMD keeps GRPO only for the stochastic part of a few-step path | cond. |
| 2512.24138 GARDO | reward hacking controlled by regularising only uncertain samples | not run | - | relevant if O2's surrogate gets hacked | cond. |
| 2210.10760 | reward over-optimisation follows a scaling law in KL from the start | the reason every pull drifted | - | read | reference |
| **2603.07700 TDM-R1** | **non-differentiable reward on a TDM few-step model: a diffusion-parameterised surrogate reward trained on ranked groups, per-step rewards on the deterministic path, TDM's KL as regulariser** | **exactly Turbo (TDM) + held-out critics scored after the snap** | not yet | GenEval 61% -> 92% at 4 NFE on SD3.5-M; scales to 6B Z-Image | **open (O2)** |
| **2411.15247 LaSRO** | **learned differentiable surrogate reward in latent space, on a pretrained diffusion backbone, for <= 2-step models** | the same as TDM-R1, one step earlier | not yet | beats DDPO and Diffusion-DPO on 2-step SDXL; says policy-gradient and DPO blur few-step models | **open (O2)** |
| 2605.26108 RTDMD | KL to a reward-tilted teacher = DM term + reward term; GRPO on stochastic steps, direct backprop on the last | the DM half is O1; the reward half needs a differentiable reward | not yet | SOTA at 4 steps on SD3/3.5/FLUX.2 | open (with O1) |
| 2511.20549 Flash-DMD | DM loss at high noise, adversarial against reals only at low noise; RL jointly while distillation continues, as the regulariser | the schedule split and "distillation keeps RL from collapsing" | not yet | 2.1% of DMD2's cost; stabilises RL | open (with O1/O3) |
| 2512.22802 ReDiF | step distillation as terminal-reward policy optimisation; non-differentiable rewards free | reward on the finished image | not yet | 4 GPU-h on ImageNet-64; unproven at T2I scale | cond. |
| 2603.21175 RSA-FT | reward hacking = sharp reward landscape; take gradients from a flattened reward (weight and input perturbation) | the same diagnosis as P4 | EOT over pixel rolls (todo/189) is its input half | our EOT and 4x4 low-pass did not fix it; the flattening needs a reward whose smooth part is data-ward, which ours is not | closed for pixel critics |
| 2207.11378 PAG | perceptually aligned gradients and robustness imply each other | the reason a non-robust critic gives speckle | - | read | reference |

## Distribution matching and adversarial distillation (the carrier change)

| arXiv | Idea | Carries to us | Tried here | Result and why | Retry? |
|---|---|---|---|---|---|
| 2311.18828 DMD / 2405.14867 DMD2 | generator moves by s_fake - s_real on noised samples; DMD2 adds a GAN on reals | real score = our data LoRA, fake score = online copy | dmd1-2 on the 97M student (student-recipe-review.md) | drifted to saturation: the CFG 3 real score carried Iris's 1.4-1.5x chroma, at only 4,300 samples/h. On Turbo (todo/190 gate 2, unguided scene-LoRA real score): one step along the difference beats noise by as much as the true real - rendition direction does (that oracle doesn't improve a finished draw either, so the step test is blind); aligned with real - rendition at +0.091 [+0.071, +0.113] (t 0.7, >32 px band dropped) where the critic gradient is 0.000 +-0.001 | **open (O1 run)** |
| **2503.06674 TDM** | distribution matching along the student's whole few-step trajectory; deterministic, step-count aware | it *is* Iris-3B Turbo's distill (distill.yaml `method: tdm`) | Turbo benched | plain Turbo matches h18 on R@1, far worse on both critics | **open (O1 base)** |
| 2311.17042 ADD | adversarial loss + score distillation for 1-4 steps | todo/166 | not run | superseded by LADD/APT | closed |
| 2403.12015 LADD | discriminator on the generator's own diffusion features at noise t | O3 | not run | the noise suppresses P4's fine-texture channel | **open (O3)** |
| 2501.08316 APT | adversarial post-training of a distilled 8B model; approximated R1 needed against collapse | O3 at 3B | not run | without R1 the training collapsed; R1 needs a double backward that FlashAttention lacks, hence their approximation | open (O3) |
| 2611.05648 TSAD | discriminator heads on the MMDiT text stream, aspect-cued | prompt-aware critic | not run | 1-2 steps; Iris is single-stream, so check the architecture first | cond. |
| 2410.14919 SiDA | score identity distillation + adversarial; student beats teacher | as DMD2 | not run | pure adversarial diverges even from a good init | reference |
| 2402.13929 SDXL-Lightning | progressive adversarial distillation; square-only distills fail off-shape at 1-2 steps | P3 | not run | multi-aspect distillation fixes it | cond. (if Turbo must draw small) |
| 2405.05967 Diffusion2GAN | distil into a conditional GAN with a perceptual loss on paired noise to image | - | not run | pairs come from the teacher, so it is bounded by the teacher | closed |
| 2512.13006 | practical guide to T2I few-step distillation | checklist for O1 | read | - | reference |
| 2604.11521 CAFM, 2602.12155 FAIL | adversarial or imitation objectives on a flow model | detail-without-a-fight.md | not run | same carrier as DUO | closed while P4 holds |
| 2402.10210 SPIN-Diffusion | self-play: reals against the model's last round | DDO's family | DDO | saturates like DDO | closed |

## Output space: the snap as part of the model

| arXiv | Idea | Carries to us | Tried here | Result and why | Retry? |
|---|---|---|---|---|---|
| 2410.06236 SD-πXL | image = H x W x n palette logits, Gumbel-softmax, optimised by score distillation | soft snap; O4 | soft-snap DUO v1-v3 (todo/189) | exact gradient through the snap; the generator then games the critic through colours (P4) | cond. (under O1/O2 only) |
| 1611.01144 Gumbel-softmax, 2206.07235 gapped ST | relaxed or better-biased categorical estimators | soft snap | v1 | as above | cond. |
| 2601.00781 REDGE | diffusion-based categorical reparameterisation; ST is a special case | better estimator for O4 | not run | - | cond. (O4) |
| 2410.06424 rotation trick | gradient through VQ by rotation, encoding the angle to the code | O4's index head | not run | 11 VQ-VAE setups improved | cond. (O4) |
| (our pix_render) | refine a soft image into palette indices | todo/163 | best pixel C2ST 0.634 | adds no detail its target lacks | cond. |
| 2509.02000, 2508.08754 | palette as a conditioning histogram or as guidance | palette-on-request | not run | colour control, not crispness | cond. |
| 2407.15595, 2406.04329, 2202.04200 | discrete or masked generation over tokens | learning-pixel-art.md | not run at scale | gives up Iris's semantics (owner) | closed for the scene model |

## Sampling, guidance and deploy-time selection

| arXiv | Idea | Carries to us | Tried here | Result and why | Retry? |
|---|---|---|---|---|---|
| 2406.02507 autoguidance, 2410.02416 APG, 2503.18886, 2506.19713, 2404.07724 | better guidance | why-guidance-works.md | yes | APG and the guidance interval are in deploy; autoguidance worse on the student | done / closed |
| 2501.15420 GFT, 2502.12154, 2210.03142 | guidance into the weights | guidance distillation of the student | todo/188 | R@1 0.281 at cfg 1 against 0.375 guided | done (Turbo has it baked in) |
| 2501.09732, 2501.06848, 2506.20701, 2405.17880 | inference-time search and rejection | best-of-n by the head | todo/189 | best-of-16: R@1 +0.172, SigLIP -0.045, KID -0.043 | **done (O5)** |
| 2510.02307 NoiseShift, 2609.02036 SelfLift, 2403.02084 ResAdapter | resolution adaptation, including for few-step models | P3 | not run | SelfLift is on-policy self-recovery for distilled models, the closest fit | cond. (if small canvases are needed) |

## Tracking

When a row's "Tried here" changes, change its row only and name the todo entry. When a new paper is added, give it
a row here as well as in README.md.

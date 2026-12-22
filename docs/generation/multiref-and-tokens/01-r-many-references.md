# R. Many references

part of [Many references, and a vocabulary of artists' patches: the owner's two ideas, gated
(2026-10-29)](../multiref-and-tokens.md) · next: [T. A vocabulary of artists'
patches](02-t-a-vocabulary-of-artists-patches.md)

### What the literature says

These are read at abstract level. The PDFs are not in papers/pdf/ yet.

Retrieval as conditioning is an established, strong idea. **RDM** (Blattmann et al., NeurIPS 2022, 2204.11824)
conditions a small diffusion model on the CLIP-space k nearest neighbours of each training image. It reports
retrieval letting a much smaller model compete, and swapping the database moving the model to a new domain without
retraining. KNN-Diffusion and Re-Imagen are the same family. Feeding *pixels* of several references to a DiT in
context is now the standard multi-reference recipe. FLUX Kontext, **UNO** (2504.02160, multi-image in-context on
FLUX's MM-DiT, with a per-reference position offset it calls UnoPE) and OmniGen2 all append reference tokens to the
sequence. Iris already has the position machinery for this: `rope_2d`'s `frame_pairs` / `frame_index` axis rotates
frame 0 by exactly zero, so the target is unchanged and references sit at frames 1..8.

### Gate R0: is there a set, and does combining it make nonsense? (`probes/multiref.py`, CPU, 2 min)

For each of the 128 scene128 prompts, R0 runs plan_prompts' text search over the LoRA's 50,912-row pool. The
target, its dupe_edges neighbours and anything at image cos >= 0.9 to it are banned. The relevance threshold is
the p10 of the text score each prompt's *own* target gets, 0.143. That is what a correct image scores, against a
random pool image's p50 of 0.027 and p99 of 0.115.

| quantity (SigLIP2 image cos unless said) | p50 | [p10, p90] |
|---|---|---|
| references kept per prompt at the threshold | 7.77 of 8 (none kept: 0%, all 8: 94%) | |
| target vs text top-1 (PLAN's single pick) | 0.802 | [0.700, 0.876] |
| target vs best single member of the top 8 (an oracle: it needs the answer) | 0.842 | [0.758, 0.896] |
| target vs mean of top 2 / 4 / 8 | 0.840 / 0.863 / **0.875** | [0.796, 0.923] at 8 |
| pairwise cos inside the set | 0.780 | [0.714, 0.852] |
| mean of the 8: nearest pool image, members banned | 0.916 | [0.887, 0.950] |
| mean of 2 random pool images: nearest pool image | 0.880 | [0.846, 0.917] |
| a real's nearest pool image (novelty.py's natural level) | 0.885 | |

**Reading it.**

* **The set carries information no single pick does.** The 8-mean sits nearer the held-out target than PLAN's pick
  by +0.073 p50. It is also nearer than the best single member chosen *with the answer in hand*, and it beats that
  oracle in 95.3% of prompts. PLAN's text-of-one-pick was already the biggest SigLIP gain on file
  (0.869 -> 0.651). A set holds measurably more of the target than the one pick PLAN reads.
* **Averaging does not leave the manifold. It goes to its centre.** The 8-mean's nearest pool image is *closer*
  (0.916) than a real image's is (0.885). A centroid of a coherent set is the most typical image of that set,
  so the averaging risk is the bland, centred subject (§ "Is composition a prompt problem?" in
  plan-compose-paint.md), not no-man's-land.
* **And nearness to a real image cannot judge a blend.** The mean of two *random* pool images reads 0.880, level
  with a real's 0.885. In a 50k pool every centroid has a close neighbour, so this probe is blind to blend nonsense
  and must not be used as the sensibility check. The random blend and the real are 0.005 apart at p50. That is
  a point gap with no interval, a tenth of the 0.05 band a real effect needs on the bench.

**So the combination is not done in embedding space at all.** The model gets the set and decides per region what
to take, and it is trained only against real targets. A blend is never a training target, so the loss pays for
picking and composing parts, never for averaging them. That turns the owner's worry into the training objective:
on each step the target is one real image, and its references are other real images that each share part of it.

### How R1 is built (`probes/iris_refs.py`, `REFS=k` in the trainer and sampler; gate `scratchpad/r1.sh` queued)

* **Data, self-supervised.** For each training image X, its references are its pool neighbours by image cos,
  with copies excluded: dupe_edges and cos >= 0.9, plan_prompts' LEAK line. If the near-copies stayed, the model
  would learn to copy, and novelty would collapse to the picks' 0.953 share. k is drawn from 0..8 per step. k = 0
  keeps the plain text path alive, which serves prompts with no references above the threshold. The order is
  shuffled so the set has no order. **Combination data is free.** A real scene's neighbours each share part of it
  (one has the castle, another the night palette), and per-phrase retrieval adds this on purpose. Split X's
  caption into noun phrases and retrieve one reference per phrase, so the model sees "knight" and "neon city"
  references composed into one real target.
* **Channel: pixels in context, not SigLIP vectors.** M3 at t 0.5 shows that the tell is how Iris renders. An Iris
  pass from the real scene itself scores SigLIP 0.777 against the bare real's 0.538. A vector reference (IP-Adapter
  or RDM style) carries content, which PLAN's text already does. Pixel references carry what the critics read:
  the palette, cluster shapes, dithering and line weight, as clean tokens the model can attend to at *every*
  denoising step. In SDEdit the real start is noised away. References enter as clean patch tokens through the
  same patch embedder, concatenated to the image stream at RoPE frames 1..k, with the timestep shared. Only the
  first `n_patches` tokens reach the final layer and the pixel blocks. The LoRA trains as now.
* **Token budget.** A 512 px scene at IRIS_K 2 is already 4,096 tokens, and rank 128 OOMs on 2.5% of steps. So
  the set shares `REF_TOKENS` (1,024): each reference at the trainer's K if it fits its share, else at native
  scale, else a native-scale crop. It is never resampled, because taking every d-th pixel turns a checkerboard
  dither flat, and dither is what a pixel reference is for. Training sets come to 678 tokens p50 and 906 p90.
* **First gate leaves out per-phrase sets.** The kNN sets come first. If those do not beat PLAN, phrase-built
  sets will not either.
* **Inference.** Text retrieval over the pool, the same search R0 ran, keeping references above 0.143, at most 8.
  A user's own references use the same input. The bench needs one more ban on top of plan_prompts': the bench's
  own reals never enter the reference pool.
* **Yardstick.** One hour against PLAN 1 h (pixel 0.612 / SigLIP 0.651), drawn at 3 / 6. It passes at SigLIP
  0.05 under PLAN at held pixel *and* a novelty share >= 0.9 within 0.1 of the reals' 0.383. A copy machine
  fails the second test.
* **Main risk.** M3 says Iris's rendering is the tell even when it starts from the answer. References in context
  differ from SDEdit because they stay clean and visible throughout the draw, but if R1 lands near M3, the
  conclusion is that no conditioning fixes the renderer and the card goes to M2's capacity question.

**Odds:** roughly 30% for a clear gain over PLAN; reaching the floor from here, about 10%. This is the best
expected value on the list, because it reuses the deployed LoRA, the bench, the retrieval code and the stored
vectors, and it also delivers the reference-image feature the owner wants.

### Gate R1 result: references in context make it worse (`scratchpad/r1.sh`, 1 h from the deploy LoRA)

The same LoRA, trained 1 h with REFS=8, drawn on the retrieval prompts at 3 / 6, with and without its references
(text retrieval kept 7.77 of 8 per prompt):

| arm | pixel | SigLIP | KID | named | R@1 | dither | novelty >= 0.9 |
|---|---|---|---|---|---|---|---|
| PLAN 1 h (`s128_plan_retr_c3s6`) | | 0.651 | | | | | |
| R1 LoRA, 0 references | 0.585 | 0.663 | 0.010 | 0.843 | 0.828 | 0.311 | 0.414 |
| R1 LoRA, 8 references | 0.620 | **0.730** | 0.014 | 0.891 | 0.781 | 0.284 | 0.367 |
| floor (reals) | 0.43 | 0.475 | | | | | 0.383 |

Paired against PLAN, 8 references are +0.078 [+0.031, +0.125] SigLIP worse. Without them the same LoRA ties PLAN,
at +0.012 [-0.028, +0.052]. The references cost 0.067 SigLIP and 0.035 pixel, and R@1 falls 0.047, so they also
pull the drawing off its prompt. Novelty passes, so the model is not copying.

**Why, most likely: train and test sets differ.** In training a target's references are its nearest *images*
(cos up to the 0.9 ban), which are much closer to it than the text retrieval used at sampling. So the model learned
to lean on the set, and at sampling it leans on references that agree less with the prompt. The hour of training
did not hurt on its own, since 0 references tie PLAN. The repair is cheap: train on `retrieve()`'s text-retrieved
sets instead of `knn()`'s. It is queued behind the rank gate. If it only reaches a tie, R stays as a feature
(user references) and is dropped as a route to the floor, which is M3's verdict again: conditioning does not fix
the renderer.

### Gate R2 result: text-retrieved training sets do not repair it (`scratchpad/r2.sh`)

R1's explanation was the train/test mismatch, so R2 retrained the same hour on `iris_refs.text_sets`. These are
the sampler's own text retrieval, run for every training row, which kept 7.77 of 8 references per row, the same
count as at sampling. It ran with 0 OOM steps.

| arm | pixel | SigLIP | KID | named | R@1 | dither | novelty >= 0.9 |
|---|---|---|---|---|---|---|---|
| R1 LoRA, 8 references | 0.620 | 0.730 | 0.014 | 0.891 | 0.781 | 0.284 | 0.367 |
| R2 LoRA, 8 references | **0.563** | 0.747 | 0.014 | 0.865 | **0.859** | 0.354 | 0.430 |

Paired against PLAN, R2 is pixel -0.058 [-0.108, -0.005], better, and SigLIP +0.095 [+0.049, +0.142], worse.
Against R1 its SigLIP is +0.017 [-0.021, +0.055], a tie. Matching the sets fixed what R1 lost on its prompts:
R@1 is 0.859 against R1's 0.781 and R1-without-references' 0.828. It also bought the best pixel C2ST on file.
SigLIP did not move, so the mismatch explained the prompt-following loss and not the realism loss. Reference
pixels in context push the draw away from SigLIP's real distribution whichever way the set is chosen. Novelty
0.430 is within 0.1 of the reals' 0.383.

**Verdict:** R is dropped as a route to the floor. It stays as a feature (the owner's "draw from these
references"), with R2's recipe, because R2 follows prompts better and reads cleaner per pixel than PLAN.

# Prompt-specific draws without CFG: what else pushes off the typical image (2026-11-07)

A brainstorm. It ranks the ways to move the generator away from the typical image and toward one that fits its
prompt, other than guidance, and before or beside EAM (todo/186). The paper citations are from memory and none is
read from `papers/pdf/` yet. Read each paper before booking its card.

**Why it is one problem.** CFG at weight w tilts the conditional by p(c|x)^(w-1), so it pays for an image that fits
*its* caption better than other captions. A generic image fits every caption about equally and earns nothing. Any
replacement must pay for that contrast. A plain caption-match score, such as SigLIP cos(x, c), does not, because a
stereotyped, poster-like image scores high against most captions of its subject. The no-CFG model's numbers are
that failure: R@1 0.281 against the teacher's 0.375 at cfg 3 / style 6.

## Ranked, best first

| # | Idea | Core mechanism | Why it fits here | Main risk |
|---|---|---|---|---|
| 1 | **Contrastive flow matching** (Stoica et al., 2025) | one more loss term: the velocity under the true caption is pushed away from the one under a shuffled caption in the batch | penalises exactly "fits every caption"; no reward, so nothing to game; one extra slice of the batch; the paper reports needing far less CFG | too much weight costs realism, so its weight needs a sweep |
| 2 | **Best-of-N, fine-tuned on the winners** (RAFT / ReST) | N draws a prompt, score them, train the adapter on the best with the plain flow loss | every target is the model's own sample, so it cannot drift far; the pick limits gaming; todo/186's best-of-8 gate already draws it | gains capped near best-of-N; repeated rounds help slowly |
| 3 | **Autoguidance, base Iris as the "bad" model** (Karras et al., 2024) | guide away from a weaker model instead of from the unconditional one | away from Iris is away from its photographic look, one of our main tells, without CFG's stereotyping and saturation; distils as the current teacher did | Iris without the adapter may be too different to be a fair "bad" model; an earlier student checkpoint is the other candidate |
| 4 | **Guidance-free training** (GFT / model-guidance) | the model trains on its own guided target, computed in the step | the distillation's goal without a separate teacher; the fallback if the two-model setup is what stalls | close enough to the distillation that it may fail the same way |
| 5 | **Diffusion-DPO on pairs ranked by a prompt reward** | learn from (better, worse) pairs of the model's own draws | `dpo._mse` exists | DPO's loss is a stand-in for the true gradient, the same weakness the critic-driven attempts died of (todo/180) |
| 6 | **Interval guidance** | CFG only in the middle of the noise schedule | most of the prompt pull and less of the over-saturation; cheap if a new teacher is distilled | it only shapes guidance, so it adds no new prompt signal |

## A prompt reward: what it must defend against

This is the owner's SigLIP match idea, the reward for #2, #5 and EAM. Its form matters more than its value.

* **Contrastive, not absolute.** Score sim(x, own caption) minus the log-sum-exp over the other captions in the
  batch, a retrieval score. In `pad/gen/reward.py` the same contrast enters the fitted head as a third class: a real
  under a shuffled caption is labelled fake (`w_mis`, the matching-aware discriminator of Reed et al. 2016).
* **Ways it can be gamed, and each defence:**
  * Text in the image: an OCR penalty (the owner's idea).
  * Adversarial textures that fool SigLIP: score after the palette projection, which snaps small perturbations away;
    average over grid-aligned crops and flips; add a second encoder.
  * A stereotyped subject in the same pose every time: track how different one prompt's draws are from each other,
    and keep the leash to the starting model (EAM's v_base term is one).
  * Poster look, over-saturated, too many colours: keep the pixel critic and the colour-count cap in the reward.
* **Judge with an encoder the reward never saw.** Once SigLIP is in the reward it cannot be the judge. The held-out
  checks are qwen3-vl asked "does this show <prompt>?", a fresh DINO probe and samples checked by eye.

## Order

* **Distillation works:** #1 on the student, cheap and complementary to guidance, then EAM with the contrastive
  reward and the defences above.
* **Distillation fails:** #1 plus #2 on the no-CFG model with the same reward, then perhaps an autoguided teacher
  (#3) distilled, then EAM from whichever is best.

The reward fit is needed on every branch, so it is written first (`pad gen-reward`, todo/186).

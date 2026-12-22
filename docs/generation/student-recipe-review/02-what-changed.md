# What changed

previous: [What the corpus is, measured](01-what-the-corpus-is-measured.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [What was checked and
kept](03-what-was-checked-and-kept.md)

1. **The noise level shifts with picture size.** The new `T_SIZE` is 0.5, against the reference side `T_REF` of 100.
   The fixed lognormal t was one schedule for a 24 px sprite and a 400 px scene, but the table shows a scene's layout
   is decided about 1.2 logit later than a sprite's. Every resolution-aware recipe shifts for this: SD3's
   resolution shift, Simple Diffusion's SNR shift, and LTX-Video (2501.00103), which shifts on the token count per
   sample, as our packed native sizes need. Our own scene LoRA agreed: T_MU 1 at side ~220 was better than 0, and
   0.5 x log(220/100) = +0.39 is in the same direction at a smaller step. 0.5 sits between the layout bands' slope
   (~0.8) and the pixel bands' slope (~0), because the loss has to keep both. Training draws
   `mu = T_MU + T_SIZE * log(side / T_REF)` per sample from the real (unpadded) area. `generate` uses the same shift
   through `schedule(steps, h, w)`, so training and sampling see one curve (`test_schedule_shifts_by_picture_size`).
2. **The model is an EMA.** There was none. EDM2 (2312.02696) uses power-function EMA, `beta = (1 - 1/t)^(gamma+1)`,
   and finds the best width at sigma_rel 0.075-0.145 for its models. Two copies are kept, gamma 16.97 and 6.94
   (sigma_rel 0.05 and 0.10). Evals, best.pt's choice, the samples and `generate` all read the 0.10 copy. The 0.05
   copy is in the checkpoint, so the other width can be scored after the run with no retraining. With EMA there is
   also no reason for an LR decay, which would have tied the schedule to a TRAIN_S fixed in advance.
3. **best.pt is chosen on scene loss** (`L_S`, the held-out scenes' x0 loss per t) when the eval has it, and on
   sprite loss only otherwise. Scenes are the priority, and a sprite-picked checkpoint could have been the one that
   gave up scene quality.
4. **Muon gets weight decay 0.1** (`WD`) on the matrices it owns. Moonlight (2502.16982) found that Muon without
   decay lets weight and update RMS grow until bf16 loses precision on long runs, and that 0.1 with matched update
   RMS (our `match_rms_adamw`) fixes it. 48 h is a long run by our standards. AdamW's own groups are unchanged.
5. **REPA can switch itself off.** It used to stay on for all 48 h. HASTE (2505.16792) shows the help peaks early.
   At low t the alignment gradient goes orthogonal and then opposes the diffusion gradient, because a recognition
   encoder discards exactly the detail the student is now learning, and HASTE ends REPA at that point. PixelREPA
   (2603.14366) found the same decay in pixel-space JiT at 256 px late in training. For pixel art, where the detail
   *is* the medium, that is the worst place for an aligner to be. Each eval now measures
   `rho = cos(grad L_diff, grad L_REPA)` over the blocks REPA trains (16 fixed batches, RNG forked so training's
   stream is untouched), logs it, and turns REPA off for good once rho < `REPA_RHO`. The default is 0, which ends it
   when the two losses stop agreeing. `repa_off` is saved with the step it happened at.
6. **No flip on captions that say left or right** (`LR_WORDS`). This is the 2.5% above, and flipping stays on for
   everything else.
7. **Training never draws a held-out scene's near-duplicate.** `near_hold` drops the dupe-edge neighbours of
   scene128 and of the eval rows from the buckets (180 rows), not from `rows()`, because the text cache is keyed by
   row position. `text_cache` now asserts that its offsets match the caption count, so a changed row list fails
   loudly instead of pairing every image with another image's caption.

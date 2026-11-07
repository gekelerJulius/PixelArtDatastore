# 188. Contrastive flow matching: pay for fitting this caption, not every caption

* **Status quo** - without CFG the model draws the typical image for a subject: R@1 0.281 at cfg 1 against 0.375 at
  the teacher's cfg 3 / style 6 (todo/185). Guidance distillation (running) moves the guided behaviour into the
  weights. Nothing in the training loss itself penalises a velocity that ignores the caption.
* **Improvement** - add Stoica et al. 2025's term: per batch, the velocity under each row's caption is pushed away from
  the velocity under a shuffled caption, weight lambda (sweep {0.05, 0.1}). It needs no reward, so there is nothing to
  game. **Yardstick** on the scene bench at cfg 1: R@1 up beyond its CI against the same run without the term, DINO
  C2ST and pixel_ens no worse than +0.01 (upper bound), samples checked by eye for loss of crispness.
* **Code ready** - no. Recheck the paper's form in `papers/pdf/` first. The term is a second forward on the batch with
  rolled captions, inside `gen.train`'s flow loss, and one recipe knob.
* **Time** - an hour to write. One extra forward per step is ~1.5x the step. A 1-hour smoke per lambda on top of the
  distilled student, bench included, so ~3 h of card. It runs after the distillation's verdict and before or beside
  EAM's smokes (docs/generation/beyond-guidance.md has the order).

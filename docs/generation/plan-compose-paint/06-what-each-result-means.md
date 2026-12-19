# What each result means

previous: [Implementation checks](05-implementation-checks.md) · part of [Plan, compose, paint: the review before it is
built (2026-10-28)](../plan-compose-paint.md)

**Retrieval plan arm** (prompt + argmax pool plan, deploy recipe):

* *pool8 and SigLIP both drop beyond their intervals, R@1 holds:* plans work even with the LoRA outside its
  caption distribution. Retrain the LoRA on mixed captions, then build the planner.
* *No movement:* either the LoRA ignores the appended text, or argmax plans carry the bias. The corrected
  ladder (picks at pool8 0.549) rules the second out: the plan's composition is right, the text channel is not. The
  oracle
  tells them apart: if the oracle moved pool8 and retrieval did not, the plan's content is the problem, so test
  the top-k plan; if neither moved, the LoRA is not reading plans, so retrain on mixed captions before anything
  else.
* *Worse on pixel or R@1:* out-of-distribution text is costing more than it buys. Retrain on mixed captions
  first.

**Oracle ladder:**

* *pool8 well under 0.790:* dense text fixes composition even out of distribution. The idea stands, and the
  composer retrain is the next card job.
* *pool8 unchanged while SigLIP dropped to 0.829:* the gain is in rendering, not layout (the description names
  colours and textures). Composition then needs the image plan.

**Composer retrained on mixed captions** (kill gate): the oracle arm must reach SigLIP 0.05 under deploy's
0.869, with R@1 within 0.03 of 0.930 on prompt + oracle plan. If not, dense text is not the lever, and the
image plan is next.

**Painter** (only after the composer passes): first the Iris recon ceiling on CPU. If snapped Iris x0 already
reads near the floor, the painter's job is the palette and grid only, and it is a small model.

## 182. OCR loss: draw the caption's quoted text as text

* **Status quo** - DUO hour 11 draws every lettered prompt ("HAPPY ...", title cards, dialogue boxes) as
  letter-shaped noise, and adds glyph soup to some plain prompts (past-ddo.md, hour 11 failure mode 1). The critics
  may learn it as a tell on their own, but only from the few 64 px crops that land on text. Owner, 2026-10-31: low
  priority, text matters little.
* **Improvement** - where the caption quotes text, run an OCR model on the rollout's final image and add a loss on
  the target string (a differentiable recogniser's CTC loss, through the same straight-through path DUO's critics
  use). Yardstick: OCR character error rate on the bench's lettered prompts against hour N without the term, and no
  loss in SigLIP or pixel C2ST beyond +-0.02.
* **Code ready** - no. Needs a small differentiable recogniser that reads pixel-art fonts (to be measured first:
  its CER on the reals' own lettering), plus the quoted-string extraction from captions.
* **Time** - ~1 day of work plus a measurement of the recogniser on reals; gated on 180 reaching its floor, since
  the critics may close the gap without it.

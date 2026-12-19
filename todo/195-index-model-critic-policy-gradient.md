# 195. Train the index model on verdicts of a varied, refitted critic set

Detail: [docs/generation/palette-index/critic-training.md](../docs/generation/palette-index/critic-training.md).

* **Status quo** - critic input gradients do not move texture (the wall), and straight-through adversarial
  training turned the 2.7M renderer into speckle in 30 min (§ 14km).
* **Improvement** - policy gradient on the index model's exact likelihoods, rewarded by pixel, prompt, crop, SigLIP
  (final + patch) and DINO-layer critics refitted on a schedule, one held out as the judge (owner, 2026-11-10).
  Yardstick: the held-out judge's AUC falls with the trained critics', and recall/diversity hold.
* **Code ready** - none. Three cheap gates first: verdicts carry across critics (bon_iris on Iris, then on G2's
  draws), within- vs between-prompt spread on G2's draws (under ~0.2 means nothing to choose from), and a short
  frozen-vs-refitted run's hacking rate.
* **Time** - gates under 1 h; a run several hours of card. **Only after 193's G2 or G4 passes on texture.**

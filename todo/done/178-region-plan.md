## 178. The owner's region plan: per-quadrant text, gated before training

* **Status quo** - closed as a realism lever, kept as a prompt-following tool (moonshots.md § region plan).
* **Improvement** - measured: Iris follows a qwen3-vl quadrant plan written into the prompt with no training
  (four-way pick 0.577 [0.507, 0.645] against deploy's 0.260 and the reals' own 0.452), and SigLIP pays
  +0.057 [+0.003, +0.114] for it. A per-crop loss is not booked until the whole-image gap moves.
* **Code ready** - `probes/region_plan.py plan|score`.
* **Time** - spent: ~1 h of card.

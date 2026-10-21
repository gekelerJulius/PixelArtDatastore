## 166. Last resort before from-scratch: adversarial distillation to a few-step sampler

* **Status quo** - the 50-step projected sampler is an ODE over an MSE
  network; stochastic sampling lowers detail (eta 1.0: 0.037, § 14jx).
* **Improvement** - only if 160, 162, 163 and 164 all leave detail short:
  ADD/LADD-style distillation of the LoRA into a 1-4 step student with a
  discriminator on frozen Iris features, sampled through the same
  projection. Yardstick: matched bench at the 160 bar, with 161's prompt
  score not below the teacher's. If this fails too, TODO 157 (sprite model
  from scratch) becomes the plan rather than the alternative.
* **Code ready** - no.
* **Time** - days of card; a 2 h kill-gate (student loss and one bench at
  its first checkpoint) before the long run.

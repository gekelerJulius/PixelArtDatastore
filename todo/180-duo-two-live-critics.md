# 180. DUO: the scene LoRA against two live critics, trained while its hourly benches improve

* **Status quo** - hour 6 (2026-10-31): pixel C2ST 0.639 (+0.037 [-0.010, +0.081] against deploy, a tie), SigLIP
  0.647 (-0.121 [-0.170, -0.075]), DINO 0.954 and rising (gaming watch). The live pixel critic is at chance on
  deploy draws (0.434-0.546) while 0.84 on rollouts: next is a CFG 1 draw scored by duo_cycle to test whether the
  unguided rollout is the gap (past-ddo.md, hours 5-6). Ghost contours are deploy's Potts finish, kept: every
  seam-free finish cost SigLIP ~0.04. Earlier, DUO from DDO r1, 2 h: SigLIP C2ST 0.713 (-0.055 [-0.096, -0.015] against deploy), prompt cos
  +0.005 [+0.002, +0.008], pixel C2ST 0.636 (+0.035 [-0.029, +0.096], a tie), fakes' orphan share 0.12-0.15 against
  the reals' 0.06. Hour 2 skipped 139 of 1,127 steps to OOM, late in the hour half the adversarial ones.
  From hour 3 the frozen base is int8 (0.070 of the LoRA's effect, grad cos 0.991, 0 skips in the smoke).
* **Improvement** - SigLIP and pixel C2ST both inside the floor (bench256: pixel 0.430, SigLIP 0.475, +-0.05), DINO
  and orphan share held out as the gaming check, prompt cos not below deploy. Yardstick per hour: the bench row
  against deploy and against the previous hour. Keep training while it improves; if pixel holds flat through
  hours 3-4 with no skips, the pixel term's weight (lam_pix ~0.01-0.06 of MSE's gradient) is the next knob.
  Parity is read off the bench's fresh C2ST, never the live critics; `probes/duo_cycle.py` after each bench checks
  for forgotten tells (a later critic > 0.05 under an earlier one on that hour's fakes).
* **Code ready** - yes: `probes/iris_caption.py` `DUO=1 QUANT=int8`, driver `scratchpad/duo3.sh` (hourly draw +
  CPU bench, stops on `scratchpad/duo.stop`).
* **Time** - card: an hour per step plus a 38 min bf16 draw; running since 2026-10-30.

Write-up: docs/generation/past-ddo.md, "DUO's first two hours, and Iris's base in int8".

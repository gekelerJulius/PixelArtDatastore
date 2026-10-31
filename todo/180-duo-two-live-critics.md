# 180. DUO: the scene LoRA against two live critics, trained while its hourly benches improve

* **Status quo** - hour 11 (2026-10-31, step 6,063): pixel C2ST 0.598 (+0.003 [-0.045, +0.050] against DDO r1),
  SigLIP 0.632 (-0.136 [-0.184, -0.090]), R@1 0.898, DINO 0.951. Hour 12 on is ADT_DEPLOY: the rollout is deploy's
  own draw, at ~25 s/step (~145 steps/h against 240), so hours are compared by step. No overfitting: draws are no
  nearer the training set than held-out reals (+0.005 [-0.003, +0.013], duo_memo), and no critic separates training
  from held-out reals (AUC <= ~0.63, duo_critfit). The open problem is that **both critics sit above DUO_ACC's 0.8
  and stay frozen**: SigLIP's heads are bit-identical across 5-7 h and 10-11 h, and the generator does not catch
  them up. Next: a frozen-critic sample test (~200 G steps; does accuracy on fresh draws fall?) to tell a weak pull
  from a blocked path. Also queued: NCOL_SCALE 0.8 / RICH 128 against hour 12 (draws fill 60% of budgets exactly).
  Details are in past-ddo.md, hours 9-11.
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

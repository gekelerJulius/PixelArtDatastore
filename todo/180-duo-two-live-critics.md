# 180. DUO: the scene LoRA against two live critics, trained while its hourly benches improve

* **Status quo** - hour 11 (2026-10-31, step 6,063): pixel C2ST 0.598 (+0.003 [-0.045, +0.050] against DDO r1),
  SigLIP 0.632 (-0.136 [-0.184, -0.090]), R@1 0.898, DINO 0.951. Hour 12 on is ADT_DEPLOY: the rollout is deploy's
  own draw, at ~25 s/step (~145 steps/h against 240), so hours are compared by step. No overfitting: draws are no
  nearer the training set than held-out reals (+0.005 [-0.003, +0.013], duo_memo), and no critic separates training
  from held-out reals (AUC <= ~0.63, duo_critfit). The open problem is that **both critics sit above DUO_ACC's 0.8
  and stay frozen**: SigLIP's heads are bit-identical across 5-7 h and 10-11 h, and the generator does not catch
  them up. Next: a frozen-critic sample test (~200 G steps; does accuracy on fresh draws fall?) to tell a weak pull
  from a blocked path. Also queued: NCOL_SCALE 0.8 / RICH 128 against hour 12 (draws fill 60% of budgets exactly).
  Hour 12 (first ADT_DEPLOY hour): acc_pix 0.829, the lowest segment but mostly in its first 40 steps when the fakes changed, acc_sig 0.871 in range. The frozen-critic test was dropped as the live run's own (no step over 0.8, full pull); the owner reads a flat SigLIP as possibly sequential (pixel tells first), so from hour 13 the log carries the critics' gradient directions (cos_ps, cos_sm, cos_pm) and the three-case rule in past-ddo.md decides between waiting and W_SIG.
  Prompt term W_TXT from hour 14: a hinge to the real's SigLIP2 image-title cosine (draws already sit level on average: -0.005 SigLIP, -0.003 CLIP B/32, CIs across 0), checked by CLIP B/32 in the hourly bench. Prompt-aware critic W_MAT from hour 15 (projection D on SigLIP pooled x the generator's caption states, relative to a wrong caption; log mat_r / acc_mat).
  Owner, 2026-10-31: no controller change (a lower ceiling, down-weighted live critics or a forced refresh are
  all patches); keep training and let the generator learn to beat the critics, with the frozen-critic test as the
  check that it can. Watch sheets (failure 2) hour to hour before deciding to skip or split them. The bench's
  neighbour-pairing gives 0.696 of its prompts a description with another subject (pigeon -> penguin), while
  training's PLAN has dropped those since hour 5; hour 12 on `scene128_retr_agree` measures how much of failure 3
  is the bench's prompts. The fresh qwen3-vl long descriptions (~4 h of card) remain the lever for what is left.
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

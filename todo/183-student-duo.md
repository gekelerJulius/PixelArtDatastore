# 183. Student DUO: reach Iris DUO hour 18 with the 97M student

* **Status quo** - Iris DUO hour 18 (LoRA on 3B, 25 DPM++ steps, ~90 G updates/h) benches pixel_ens 0.695, siglip
  0.607, kid 0.009 on scene128 (`s128_duo_18h_twin3`). The student w3 at 50 steps is pixel 0.631, siglip 0.996,
  kid 0.172. Every adversarial run on the student so far (adv1-3, dmd1-2, DDO) failed before the controller and the
  pixel critic existed. 2026-11-01: sduo1-3 (LR 1e-4) collapsed or dropped the prompt; **sduo4 at LR 1e-5** in 25
  min took 8-step pixel 0.881 -> 0.562 (past Iris) and KID 0.266 -> 0.149 with R@1 held at 0.406; the gaps are siglip
  (0.990 vs 0.607) and R@1 (vs Iris's 0.898). The student-only line plateaued at KID ~0.12 (sduo4 h2, sduo6). Finishing
  SANA ft8615's layouts from t 0.6, sduo4 h2 ties Iris on R@1 (0.914) and pixel (0.574) with KID 0.061, siglip 0.942
  left; sstart1 trains DUO on that path (`DUO_START`).
* **Improvement** - Iris's DUO critics and controller on the full 97M student, drawing from noise in 8 steps with a
  G update every step ([student-duo.md](../docs/generation/student-duo.md) tabulates every difference). Yardstick:
  the 8-step + finish bench against `s128_duo_18h_twin3`, with siglip within +0.05 and pixel within +0.05. If it
  fails, ablate the differences towards Iris's choice one at a time.
* **Code ready** - yes: `DUO=1` in `probes/student.py`, `FINISH=1` in `probes/student_swap.py`.
* **Time** - hours of card per arm; first verdict from the first two hourly benches.

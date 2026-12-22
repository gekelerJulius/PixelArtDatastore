# The gradient noise scale (2026-10-27): the layout is learned at 1% signal per step

previous: [The student's text encoder carries half of Iris's caption information
(2026-10-27)](09-the-student-s-text-encoder-carries-half-of-iris-s.md) · part of [What a 10-minute budget per image
changes, and what it does not (2026-10-26)](../time-budget.md) · next: [A pretrained layout stage: SANA-0.6B untuned,
finished by w3 (2026-10-27)](11-a-pretrained-layout-stage-sana-0-6b-untuned-finish.md)

The contact sheet of reals, w3_pal and Iris DDO says where the gap is. w3 gets each scene's composition and colours,
and its objects melt: the dog in a raincoat is a yellow smear and the mushroom person is a red blob. Iris draws the
same prompts with clean objects. `GNS=K` in `probes/student.py` takes K micro-batches at frozen weights and prints
McCandlish et al.'s simple noise scale (1812.06162), B = tr(Σ) / |G|², in batches of 8,192 tokens. `GNS_T` pins t.
`KD_W` fixes the KD mix. All runs are at w3 on the corpus with REPA on, as the trunk trains (`scratchpad/gns_t.sh`,
`scratchpad/gns_kd.sh`).

| draw | B (batches) | \|G\|² | tr(Σ) |
|---|---|---|---|
| training's own t mix (K 256) | 40 | 0.020 | 0.80 |
| t 0.1 | 2.9 | 5.29 | 15.1 |
| t 0.3 | 3.6 | 0.128 | 0.46 |
| t 0.5 | 11 | 0.0146 | 0.16 |
| t 0.7 | 26 | 0.0052 | 0.14 |
| t 0.85 | 94 | 0.0027 | 0.26 |
| t 0.95 | 100 | 0.0105 | 1.06 |
| KD cache draws (t 0.6-0.98), real target (KD_W 0) | 59 | 0.012 | 0.73 |
| the same draws, guided Iris's x0 as the target (KD_W 1) | 1.9 | 5.33 | 9.9 |
| the same draws, half and half (KD_W 0.5) | 2.5 | 1.24 | 3.1 |

* **The batch is two big scenes, and at high t it would need a hundred.** Low t, where the texture is learned, is
  close to efficient at 8k tokens. Above t 0.7, each step's mean gradient is 1-4% of its noise. That is the
  layout, and it is what the samples lack.
* **Accumulation is not the fix on one card.** Below the noise scale, steps fall in proportion to the batch while
  each step costs the batch in time. The card is already at 100%, so ACCUM (now in `student.py`) buys samples, not
  wall clock. It is kept for a run where the optimizer's step count matters, and the trunk is not using it.
* **The noise at high t is the target's.** One real image stands in for every picture consistent with x_t.
  Against the same t, noise and captions, Iris's x0 gives a mean gradient 435x stronger and a noise scale of 1.9
  batches instead of 59. Part of that |G| is guidance, because the cache is CFG 4.5 / STYLE_CFG 9, so the student
  is being pulled to a guided x0 and not to a posterior mean. The hi_kd gate drew that expert at CFG 3 on top (the
  next section asks whether that hid its gain). A guided target costs 2.1 s of Iris per 512 px image (0.48 img/s,
  biggest first), against about 0.15 s per image for a real-image step.

### Was hi_kd's tie double guidance? No (2026-10-27)

hi_kd learned CFG 4.5 targets and was then drawn at CFG 3. If the second guidance overshot, a lower draw CFG would
show the KD expert's gain. Both experts were redrawn at CFG 1 and 1.5, swapped onto w3 at t 0.6
(`scratchpad/kd_cfg.sh`). The values are diffs on scene128, with paired 95% CIs.

| arm | pixel | KID | R@1 |
|---|---|---|---|
| hi_re at CFG 1 − w3_r | +0.039 [-0.063, +0.138] | +0.072 [+0.051, +0.088] | -0.266 [-0.367, -0.164] |
| hi_kd − hi_re, both at CFG 1 | -0.034 [-0.071, +0.002] | +0.012 [-0.004, +0.027] | -0.047 [-0.117, +0.016] |
| hi_re at CFG 1.5 − w3_r | -0.031 [-0.120, +0.054] | +0.046 [+0.030, +0.063] | -0.148 [-0.242, -0.055] |
| hi_kd − hi_re, both at CFG 1.5 | +0.001 [-0.041, +0.045] | -0.004 [-0.018, +0.009] | -0.047 [-0.133, +0.031] |

* **Lowering guidance hurts both experts by the same amount.** KID rises by 0.05-0.07 and R@1 drops by 0.15-0.27.
  KD minus reals stays within ±0.02 KID at every CFG. That bound is a sixth of the 0.123 that Iris's layout closes.
* So hi_kd's tie is not a guidance artefact. The guided target's strong gradient (|G|² 435x) is mostly the
  guidance gap, which the draw's CFG already supplies, and not layout knowledge the student lacks. An unguided
  (CFG 1) Iris target, the posterior mean, is the remaining form of this idea. Its noise scale is measured next.

### The unguided Iris target, and where the high-t loss sits (2026-10-27)

`scratchpad/kd_unguided.sh` drew a CFG 1 Iris cache (1,024 images at t 0.6-0.98, 1.31 img/s, so 290 h for the
corpus) and took w3's noise scale on it, K 128:

| target on the cache's draws | B (batches) | \|G\|² | tr(Σ) |
|---|---|---|---|
| the real image (KD_W 0) | 37.6 | 0.026 | 0.96 |
| unguided Iris's x0 (KD_W 1) | 16.0 | 0.237 | 3.8 |

* **Without guidance, the teacher cuts the noise scale 2.3x, not 31x.** Its mean gradient is 9x the reals' own. If
  Iris's x0 were the corpus's posterior mean, the two would be the same vector. That 9x is therefore mostly Iris's
  distance from the corpus (CFG 1 Iris is washed out), and pulling the student there teaches Iris's bias, not the
  layout. At 290 h of cache, this lever is not booked.
* **The high-t band is on a floor, not short of samples.** w3's held-out L_S at t 0.9 went 0.1059 → 0.1023 from
  3.5 h to 26 h of trunk, while t 0.1 fell 32% (0.00158 → 0.00108). hi_re, 1 h above t 0.6 with 2.5x the high-t
  samples per step, moved t 0.7 by 0.2% (0.04459 → 0.0445). Iris's L_T on the same scale is 0.0416 at t 0.7 and 0.140
  at t 0.95, against w3's 0.0446 and 0.1437. The objects Iris draws and w3 melts are worth 3-7% of held-out MSE.
* That reopens § 2's "bigger is not the lever". The scaling fit is about loss at a data-limited optimum, and at high
  t w3 is neither falling with more data nor with more samples. `probes/grow.py` doubles w3's depth as the same
  function (each block followed by a zero-output copy), so 1 h of hi_re's recipe on it tests capacity alone.

### The capacity gate: the loss moves and the samples do not (2026-10-27)

deep_hi is w3 grown to 24 blocks (182M parameters, `probes/grow.py`), trained exactly as hi_re was: 1 h above t
0.6, LR 1e-4, 900 s sqrt cooldown. It runs at 0.36 s/step against w3's 0.30 (`scratchpad/deep_hi.sh`). It is drawn
above t 0.6 with w3 below.

| held-out L_S at t | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|
| w3 | 0.04459 | 0.06491 | 0.10233 | 0.14369 |
| hi_re (1 h, 12 blocks) | 0.04450 | 0.06463 | 0.10204 | 0.14349 |
| deep_hi at 30 min | 0.04421 | 0.06395 | 0.10089 | 0.14135 |
| deep_hi at 1 h | 0.04413 | 0.06389 | 0.10078 | 0.14117 |
| Iris L_T | 0.0416 | - | - | 0.140 |

On scene128, as paired diffs:

| | pixel | KID | R@1 |
|---|---|---|---|
| deep_hi − w3_r | +0.024 [-0.019, +0.068] | +0.014 [-0.002, +0.027] | +0.000 [-0.094, +0.094] |
| deep_hi − hi_re | **-0.055 [-0.096, -0.016]** | +0.003 [-0.010, +0.013] | **-0.102 [-0.188, -0.016]** |

* **The depth is used.** The 12-block expert moved 0.2% in its hour, and the 24-block one moved 0.8-1.6%, most of it in
  the first 30 min. That closes 11-63% of the distance to Iris's held-out error, depending on t.
* **The samples ignore it.** KID ties hi_re within ±0.012, a tenth of the 0.123 that Iris's layout closes, and R@1
  drops 0.10. The extra capacity bought the posterior mean, the part of high-t MSE that is a blurrier average, and
  not the objects. Held-out x0 MSE at high t does not rank layouts: Iris and w3 are 3-7% apart on it and 0.12 apart on
  KID.
* So "the student is too small" is not shown at this horizon. One hour cannot rule out a grown trunk trained for days,
  but nothing here predicts it would pay. The yardstick that would is a layout metric on the draws, not on L_S.

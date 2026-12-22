# 160. The Iris LoRA draws half the reals' detail: change the objective, not the step count

* **Status quo** - the projected sampler (§ 14jw) + tagged LoRA draws clean,
  on-grid, prompt-following pixel art at pixel C2ST 0.66 and SigLIP C2ST
  0.85, edge share 0.076 against its own prompts' reals' 0.156 (§ 14jx).
  Seven times the training (`s9000`) and every sampler knob tried (CFG 2,
  eta, shift 2 / 8) moved nothing or lost. MSE learns the conditional mean.
* **Improvement** - both critics at 0.5 within their intervals on the matched
  bench, edge share and background share at the reals', isolated-pixel share
  no higher than the reals' 0.051. Yardstick: `scratchpad/bar.sh` + the two
  C2STs on `tags2.json`, n = 64; a claimed tie is re-run at n >= 256 against a
  real-vs-real control, because at n = 64 the interval is +-0.1.
* **Code ready** - yes: `EDGE`/`DETAIL=map` and `ADV` in
  `probes/iris_caption.py`, both on the predicted x0 at t < 0.5, adaptive
  weights, instance noise, discriminator throttle at 0.9, NaN skip. Running
  as `chain-l` (1 h each from `s9000`, then the bench).
* **Time** - ~3 h of card for the two arms. If one helps: extend it, then
  combine. If neither: train on the dense two-thirds of the set, then the
  MaskGIT refiner (`probes/pix_render.py`, best pixel C2ST so far 0.634) on
  detail-matched targets, then rank or late-block unfreezing, and adversarial
  few-step distillation last (days).

**Decision tree, read off chain-l's two benches** (gaming flags first: an
edge gap above zero, isolated share over 0.051, or noisy pairs at a better
C2ST void an arm's win):
* **one arm closes >= half the edge gap** -> resume it from `last.pt` while
  it keeps improving at the 30-min evals; then the other term on top; then
  100 steps / CFG 4.5 on the winner; then 161 to certify.
* **both help a little** -> combined arm, 1 h; still short -> 162.
* **small canvases close, big ones do not** -> 162 (b), scale in the caption.
* **neither moves edge share** -> 162 (a), then 163 (the refiner), then 164
  (capacity), then 166; TODO 157 only after 166.
* **the discriminator saturates** (d_acc pinned at 0.9, generator term
  flat) -> raise the instance noise, not the weight; **it never learns**
  (d_acc ~ 0.5) -> no signal, rerun with less noise before reading it.

**Read 2026-10-21 14:00:** the map arm closed the pixel gap (0.513, inside
the real-vs-real floor) and took SigLIP 0.854 -> 0.689 in 1 h; the ungated
critic arm damaged the LoRA (§ 14jx). Branch taken: extend the map arm
(`chain-m`, benches at 2 h and 3 h), then `ROT=0` and map + gated critic
(`chain-n`). SigLIP is the gap left; if it stalls above the floor, the next
lever is the pref axis it reads (reward fine-tuning on the taste head,
first-approach.md's DiffusionNFT step), not more pixel-level loss.

**Read 2026-10-21 22:00: the x0 terms ask for the wrong answer.** EDGE = 1.5
narrowed the trainer's edge_gap and benched worse; the gated critic stayed at
d_acc 0.508 (gate ~0.05) on x0 at t < 0.5. MSE's x0 at t = 0.3 is the mean
over drawings that fit x_t, and *should* be sparser than its real: a
flow-matching ODE turns those means into a sample, detail included, when the
field is accurate. So a term that pulls the x0 to the real's density pulls
against the correct target, and the two fight by construction. The fix is a
loss whose optimum is the data distribution, graded where the gap is
(finished samples), or finding why an accurate-in-principle ODE lands flat.
`chain-r` asks which: the x0 edge gap per t (`LADDER=1`), and plain ODE +
end snap at CFG 3 and 1 against the projected arm. Then, by its answer:
* **gap open at t <= 0.05** (the network cannot draw detail it is nearly
  given) -> first `T_MU=-1` (0.16% of steps land at t < 0.05 today, 2.6%
  after; MSE stays the only target), then 164 (capacity), then
  reward/adversarial training on samples.
* **ladder closes, snap arm denser than pal** -> the per-step projection
  commits a mean to flat regions: project later (T_FIT / T_FREEZE lower), or
  only at the end with the refiner.
* **ladder closes, CFG 1 denser than CFG 3** -> guidance is the simplifier:
  autoguidance (guide with a weaker LoRA, not the null caption). chain-r
  already benches it (`AG=` the half-trained parent `iris_x0_map/s3600`,
  weight 2, `diag_ag2`).
* **ladder closes, nothing in the sampler moves it** -> the field's error is
  small per step and compounds: discriminator guidance (a time-conditioned
  real-vs-sample critic on x_t, its log-ratio gradient added to the velocity;
  the generator is not trained, so nothing fights MSE), then DiffusionNFT on
  samples with that critic as reward, then 166.
`chain-q` (162's dense subset and size line) runs after it either way.

**Read 2026-10-21 23:00: the ladder closes; the loss is in sampling.** The x0
edge gap on held-out reals is -0.029 / -0.011 / -0.0048 / -0.0020 / -0.0018 /
-0.0009 at t = 0.5 / 0.3 / 0.2 / 0.1 / 0.05 / 0.02. So the network draws
detail when its input is a real's x_t, and the `T_MU` branch is not taken: at
4x, one art pixel's SNR is 16x the nominal one, so its detail is decided at
t 0.2-0.5, not near 0. e15adv benched pixel 0.645 [0.549, 0.744] / SigLIP
0.637 [0.541, 0.731] / edge p50 0.109, which is e15 within the interval.
The plan with its literature is
[detail-without-a-fight](../../docs/generation/detail-without-a-fight.md):
chain-r's snap / CFG / AG pairs, then a sampler sweep (guidance interval,
later projection, SDEdit from real), then TODO 167 (DDO).

**Read 2026-10-22: projection costs detail, SigLIP prefers it; AG is dead.** On
EMA30 at CFG 3, the unprojected trajectory (snap) has edge p50 0.140 against
pal's 0.127 (real 0.156), with pixel C2ST unchanged (0.609 / 0.610) and
SigLIP worse (0.628 against 0.572). The palette projection costs about a third
of the edge gap, so cause 2 is real but is not the whole gap. Autoguidance at
weight 2 against `iris_x0_map/s3600`, with no text CFG, is worse on every
number: pixel 0.822, SigLIP 0.893, edge p50 0.085, Lrange 0.43 against
real's ~0.60. The samples are washed out, so it is not a substitute for CFG.
CFG 1 and the two guidance intervals died on a sampler bug (fixed, 92a96e9)
and rerun ahead of DDO.

**Read 2026-10-22 (2): the sampler family is closed.**
- *Late projection.* T_FIT 0.2 is adopted: edge 0.137, inside both critics' intervals.
- *SDEdit from the bench's own reals.* From t0 0.5 or lower, the network recovers large-canvas detail (fg edge 0.266 /
  0.271 against the reals' 0.264). The deficit is laid down over t 1.0-0.5.
- *CFG 1 and both guidance intervals.* (0.22, 0.84) and (0, 0.7) are each worse on both critics, 0.83-0.96. Their
  contrast collapses, Lrange 0.38 against the reals' 0.60, and none of them adds detail.
- *Colour count.* Every fake has 16 colours whatever its prompt asks. Cutting reals to 16 moves neither critic
  (`probes/quantreal.py`). So `NCOL` is a palette-following fix for crisp and soft prompts, not a fix for this entry.
- *Prompt following* (`probes/prompt_follow.py`). Subjects are followed as well as by the reals (R@1 0.95). Detail words
  follow at rho 0.6. Shading words do not, with the CI spanning 0. Dither arrives at a third of the asked amount.

What is left is the objective. Next is TODO 167, DDO, in chain-t.

**Done 2026-10-22.** No x0 loss carried the detail. DDO did (TODO 167), and with chroma matched
(TODO 168) both critics sit inside their floors at n = 64. Certification moves to 161 and 168.

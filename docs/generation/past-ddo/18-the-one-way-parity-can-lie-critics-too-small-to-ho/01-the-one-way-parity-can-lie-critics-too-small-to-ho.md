# The one way parity can lie: critics too small to hold every tell (2026-10-30)

part 1 of [The one way parity can lie: critics too small to hold every tell
(2026-10-30)](../18-the-one-way-parity-can-lie-critics-too-small-to-ho.md) · next: [Hour 12: the frozen-critic test is
the live run (2026-10-31)](02-hour-12-the-frozen-critic-test-is-the-live-run-202.md)

The owner's caveat on "the critics learn every tell". A critic can only hold as many tells at once as its capacity
allows. Too small, and it drops an old tell to learn a new one, the generator brings the old one back, and the run
circles below dataset level while the live critics read near chance. DUO's replay does not stop this on its own: it
is the last 512 fakes (about 40 min) and starts empty at each hourly restart.

Two readings catch it, both from `probes/duo_cycle.py` (CPU, about 15 min, run after each hourly bench):

* **Forgetting matrix.** Every saved critic scores every hour's bench fakes against scene128's reals. Later fakes
  are better, so a healthy later critic flags an earlier hour's fakes at least as well as that hour's own critic.
  A cell more than 0.05 under the diagonal is a forgotten tell.
* **Capacity gap.** The newest critic's AUC on the newest fakes beside the bench's C2ST, which trains fresh
  classifiers from scratch on the same samples. A live critic near chance while the fresh one still separates
  them means the live critic is behind, not the generator done.

The bench's fresh C2ST is the yardstick for parity, never the live critics' accuracy. The named stats' per-statistic
AUCs across hours are the third witness: a statistic that goes to 0.5 and comes back is a cycle by eye. If cycling
shows up, the levers in order: a long replay that survives the restarts (a reservoir over the whole run), then
more critic capacity (a wider pixel net, a fourth SigLIP layer).

`crit_{h}h.pt` holds the critics at each hourly run's end from hour 6 on; 3.5 h and 5.0 h were lifted out of `last.pt`
(hour 4's was overwritten first).

First reading (hour 3.5's critic, the only one saved yet): SigLIP critic AUC 0.887 / 0.866 / 0.856 on hours 1-3's
fakes, falling as the fakes improve and well above the bench's fresh 0.667, so it is not behind. The pixel critic
reads 0.553 / 0.536 / **0.503**: at chance on hour 3's fakes, while the bench's fresh pixel C2ST says 0.571 and the
named stats 0.837. That is the capacity-gap pattern. Two readings are not separated yet: the live critic is behind,
or it trained on training rollouts (a partial denoise from t >= 0.3) and is judging full deploy draws it never saw,
through 4 crops an image. The hour-5 and hour-6 rows tell which. If the gap holds on the newest fakes from rollouts
too, the pixel critic's capacity is the knob.

Hour 4 against hour 3: pixel +0.021 [-0.027, +0.070], SigLIP +0.024 [-0.019, +0.065], both ties; KID +0.003
[+0.001, +0.006]. Prompt dither-following fell 0.342 -> 0.218 (Spearman, n = 128, hour 1 read 0.223, so within its
noise). Pixel against deploy turned significant (+0.059), and its four hourly reads (0.590 / 0.636 / 0.571 / 0.660)
are one band at n = 128, no trend. Hour 4 carried a mid-hour restart (replay emptied, W_PAL off) and the orphan term
without the dither exemption, which landed with hour 5. The fakes' orphan share in training fell 0.14 -> 0.10 within
the half hour. Hours 5-6 decide: SigLIP has to move again, pixel has to leave its band downward.

### Hours 5-6, ghost contours, and the pixel critic on deploy draws (2026-10-31)

Hour 5: pixel 0.668, SigLIP 0.658. **Hour 6: pixel 0.639, SigLIP 0.647**, the best of the run. Against deploy, SigLIP
is -0.121 [-0.170, -0.075] and pixel +0.037 [-0.010, +0.081], a tie for the first time since hour 3. Against
plan-r1, both are ties. DINO, the held-out check, moves the other way: 0.925 -> 0.947 -> 0.954. That is the gaming
signal to watch: if it keeps rising while SigLIP falls, the run is fitting SigLIP's view and not the data.

**The ghost contours are deploy's Potts finish, not the model.** Each draw is saved raw (`raw_pal`) and finished
(`pal`). Raw skies are smooth, and every 1 px wavy outline appears in the finish. The cause is the penalty:
`pixcolor.potts` charges a pair closer than SOFT `soft + any` = 0.0075 and a farther pair only `any` = 0.0015. A
boundary pixel between two close shades pays 2 x 0.0075 to keep either, and 4 x 0.0015 + SOFT^2 ~ 0.0096 to become
a third colour >= SOFT away. The cheapest state of a ramp is therefore a seam (`tests/test_probe_potts_seam.py`
reproduces it on a synthetic boundary).

The finish still wins on the bench. Every seam-free variant loses SigLIP. On hour 5's 128 raw draws,
re-finished offline (`probes/potts_seam.py`, chroma x0.8 after, as deploy):

| finish | pixel | SigLIP | named | dither rho | thin share (reals 0.102) |
|---|---|---|---|---|---|
| none (raw) | 0.691 | 0.739 | 0.936 | | 0.272 |
| deploy 0.006,0.0015 (offline control) | 0.668 | **0.657** | **0.845** | 0.277 | 0.109 |
| mono 0.002 (every differing pair >= a near one) | **0.633** | 0.697 | 0.897 | **0.369** | 0.073 |
| mono 0.0075 | 0.672 | 0.700 | 0.938 | 0.164 | 0.059 |
| 0.0045,0.003 (near as deploy, far past the seam threshold) | 0.690 | 0.697 | 0.893 | 0.307 | 0.068 |

The offline control reproduces the shipped `pal` row to the third decimal (0.668 / 0.658). Each SigLIP read has
about +-0.045 of CI, but all three seam-free arms land 0.040 above deploy, the same direction. A likely reading
is in the last column: the reals draw 1 px lines (outlines) at 0.102, the deploy finish 0.109, and the seam-free arms
0.06-0.07. The seams stand in for line work that the model does not draw. So the finish stays, and the fix is the
model's: once its raw output has the reals' line work, the ramps that turn into seams are gone too. No term is added
for this. The critics judge the raw rollout, where the missing lines are visible to both of them.

**The live pixel critic does not transfer to deploy draws.** `duo_cycle.py` now scores what the critics trained on:
reals snapped to 64 colours as in `real_nat`, and the raw draws (ARM=raw_pal). Its first version fed native reals
and finished draws and read 0.426 on hour 5, which reflects the probe's own mismatch.

| critic | AUC on hours 1-5's deploy draws | bench's fresh C2ST |
|---|---|---|
| SigLIP, hour 6 | 0.943 / 0.920 / 0.911 / 0.923 / 0.901 | 0.658 (hour 5) |
| pixel, hour 5 | 0.540 / 0.537 / 0.541 / 0.546 / 0.532 | 0.668 (hour 5) |
| pixel, hour 6 | 0.513 / 0.507 / 0.495 / 0.468 / **0.434** | |

The SigLIP critic carries over to deploy draws and forgets nothing. The pixel critic runs 0.84 accurate on training
rollouts and sits at chance on deploy draws, below it on hour 5's. A fresh classifier separates those same draws
at 0.668. Its tells are therefore the training rollout's, and deploy draws do not carry them. The two pipelines differ
in three ways:

* The rollout is unguided. Deploy runs CFG 3 and style CFG 6.
* The rollout starts from a noised real at t <= 1 on the Euler grid. Deploy starts from noise on the 25-step DPM grid.
* The rollout gets a plain k-means snap at the real's count. Deploy fits its palette inside the loop from t 0.2.

The first is the likeliest, since guidance changes texture and chroma (deploy's chroma x0.8 exists because of it). The
test is one GPU pass once hour 8 ends: draw the 128 prompts at CFG 1 / style CFG 1, then score them with
`duo_cycle.py`. If the pixel critic's AUC rises toward its training accuracy, guidance is the gap, and the rollout
needs it. The bench still improves hourly, so the rollout's tells and deploy's overlap in part.

**Guidance stays, so the rollout gets it (2026-10-31).** The owner asked the other way round first: could deploy drop
guidance instead, since DUO's rollouts, and so all its critic pressure, are unguided? CFG 1 / style 1 at chroma 1,
paired against the same hour's deploy draw on scene128 (`scratchpad/guidance_check.sh`):

| hour | pixel_ens | SigLIP | R@1 |
|---|---|---|---|
| 0 (DDO r1) | +0.210 [+0.142, +0.280] | +0.212 [+0.156, +0.273] | -0.188 [-0.266, -0.109] |
| 3 | +0.199 [+0.115, +0.284] | +0.246 [+0.175, +0.315] | -0.195 [-0.273, -0.117] |
| 8 | +0.233 [+0.162, +0.303] | +0.274 [+0.206, +0.342] | -0.258 [-0.336, -0.180] |

Every interval clears zero by more than 0.1, and the gap widens with training: unguided SigLIP did improve
(0.980 -> 0.914 -> 0.927) but guided improved more. Chroma x0.8 on CFG 1 costs a further +0.034 pixel. Guidance is
also not the source of the noisy texture: hour 8's raw near-shade share is 0.83 unguided against 0.63 guided
(reals 0.16), orphans 0.129 against 0.108. So from hour 9 the rollout runs deploy's mix (ADT_CFG 3, ADT_STYLE 6,
the style-less row from the training caption split as the sampler splits it), with W_NEAR 0.3 on. Hour 9 kept all
three rows on the graph and lost 12 of ~180 steps to OOM, every one a scene of 74k px or more, so from hour 10 the
null and style-less rows carry no gradient. Steps are ~3x slower (16-19 s against 5.3 s).

### Hours 9-11, and the rollout made deploy's own draw (2026-10-31)

Scene128 bench, deploy preset (lower is better on the AUCs):

| hour | steps | pixel AUC | SigLIP AUC | R@1 | dither | DINO C2ST |
|---|---|---|---|---|---|---|
| 9 | ~180 | 0.592 | 0.662 | 0.859 | 0.385 | 0.944 |
| 10 | 241 | 0.606 | 0.627 | 0.906 | 0.159 | 0.948 |
| 11 (T_S_LO 1) | 239 | 0.598 | 0.632 | 0.898 | 0.189 | 0.951 [0.926, 0.972] |

Hour 11 against DDO r1: SigLIP -0.136 [-0.184, -0.090] and pixel +0.003 [-0.045, +0.050]. Starting every rollout at t =
1
(T_S_LO 1) moved nothing on its own. The live pixel critic went from 0.82-0.89 to 0.95-0.97 under it, and its AUC
on the bench's deploy draws is still near chance. So what it learned from the rollout was the rollout's tells.

**The draws ran on int8 from hour 3.** `iris_roundtrip.load` reads QUANT from the environment, and duo3.sh exported
`QUANT=int8` for the training base, so its draws inherited it. Hours 1-2, the CFG 1 checks and DDO r1's baseline drew
bf16. Every "vs DDO" difference above therefore also carries int8 against bf16. DEPLOY now pins `"QUANT": "int8"`
because that is what was being judged from hour 3 on.

**ADT_DEPLOY (hour 12 on).** The rollout is `Projected.rollout`, the same method deploy's pal draws call. Its
settings are the preset's: DPM++ 25 on the shift-4 grid, grid projection at every call, PALFIT resid at the
prompt's budget from T_FIT 0.2 (so in effect at the last call), unguided at t = 1, then CFG 3 and style 6, then
Potts and chroma x0.8. Gradient runs straight-through: the soft block mean takes the gradient of the hard
palette and the finish. ADT_K = 2 random calls keep their graph, and the two guidance rows that carry no gradient
are no_grad. `tests/test_probe_iris_palsample.py` pins rollout == FlowDPMSolver.sample (max diff 9.8e-7 on CPU, 0
uint8 pixels). That leaves no code-path difference between what the critics see and what is judged. The price is
**~25 s/step against 15**: the card is at 100% for 75 forwards a step. An hour is now ~145 steps against 240, so
hours are compared by step count from here, not by hour number.

**Overfitting, measured two ways.** At batch 1 the run has seen ~6,100 of 43,695 training rows, so 0.14 epoch.
Memorisation should not be possible yet, but it is watched anyway:

* *Generator copying* (`probes/duo_memo.py`). Each draw's nearest training row by SigLIP2 cosine, against the
  bench's held-out reals' nearest training row for the same prompt. DDO r1 is +0.0025 [-0.006, +0.011], and hours
  1-11 are +0.003 to +0.007, all with intervals that include 0. Hour 11 is +0.0052 [-0.0030, +0.0129], and the bound
  is an eighth of the 0.10 from a typical neighbour (p50 0.89) to a recolour (0.99, docs/measured/duplicates.md § 13).
  The closest draws (0.966 max, against 0.988 for a held-out real) share a subject with their neighbour and not a
  drawing (compass rose, sunset ridge).
* *Critic memorising its reals* (`probes/duo_critfit.py`). Each hourly critic scores 128 training reals against the
  128 held-out reals. AUC 0.5 means it learned pixel art and not these images. Of 192 training rows drawn, 68 survived
  `prepare` and the
AREA cut. Every critic from 3.5 h to 11 h is 0.48-0.57 on both heads, and every interval includes 0.5 (hour 11:
SigLIP 0.538 [0.448, 0.625], pixel 0.508 [0.424, 0.597]). At this n the probe rules out only AUC above ~0.63, a
quarter of the way from chance to a critic that knows its reals perfectly. That is enough for a run at 0.14 epoch;
rerun it with more rows once the run passes 1 epoch. ADA's r_t is not readable here: the pixel critic's sign
threshold drifts (it scores 0-100% of reals as real depending on the hour) because the controller holds accuracy on
fakes and reals together.

**Both critics are mostly frozen, and the generator does not catch them up.** That probe turned up something
else. SigLIP's heads are bit-identical from 5 h to 6 h, 6 h to 7 h, and 10 h to 11 h, and moved 0.8% from 7 h to 8 h.
The pixel critic moves 8-17% an hour. The cause is the controller: above DUO_ACC's 0.8 a critic skips its step,
"and the generator catches up". After hour 2, SigLIP's accuracy on the newest fake sits at 0.83-0.96, so it trains
on 0-10% of steps. The pixel critic is at 0.86-0.95 and trains on 5-15%. A critic frozen while it wins at 0.9 for
4,000 generator steps, at full pull (duo_gate = 1), means the generator's gradient does not move what the critic
reads. The controller skipping a winning critic is not the fault. The bench plateau (SigLIP 0.627-0.662, pixel
0.59-0.61 over hours 9-11) is the same fact seen from outside. This is the next question, and a sample answers
it: freeze both critics, take ~200 generator steps on a fixed prompt set, and measure whether their accuracy on
fresh draws falls. That separates "the pull is too weak" (W_SIG / W_PIX, or ADT_K above 2 of 25 calls) from "the
straight-through path does not carry it". Hour 12 on deploy rollouts is a partial answer already: the pixel
critic's accuracy fell from 0.93 to 0.79 within the first ~40 steps and it resumed training, while SigLIP stayed
at 0.88-0.90.

**More data is not the lever yet.** The gated pool at the run's cut (pref >= 4, sides 128-512) is 51,058, and the run
uses all of it but the AREA cap and the bench. Loosening widens it: pref >= 3.5 is 101,791 (115,230 to side 768),
and pref >= 3.0 is 146,073. That is worth doing once training passes ~1 epoch, which is ~300 h of card at ~145
steps/h. Before then a new row costs as much as a repeat would and is not seen any sooner. The sign to act on is
the critics' train-vs-held-out AUC rising, or draw - real in duo_memo leaving zero.

**Hour 11's draws by eye (128 prompts, real beside draw).** On grid, crispness and palette discipline at 3x zoom,
the draws are hard to tell from the reals: no off-grid pixels, flat fills, clean outlines, and dither where the real
has it. Most failures are content, not medium:

1. *Text is glyph soup.* Every prompt with lettering in the real ("HAPPY ...", title cards, dialogue boxes,
   signatures) comes out as letter-shaped noise, and some draws add it without being asked (a "Your new ..." corner
   on a plain night sky). This is the commonest tell a person would catch. The base model has no text skill at
   this scale, and the critics see it only on the few crops that land on it.
2. *Multi-panel and sheet prompts drift in content.* Character sheets, "four backgrounds" and portrait-plus-icon
   sets keep the layout but not the subject: three clown portraits came back as six black cats in hats.
3. *Named IP and odd species fall back to a neighbour.* Buzz Lightyear became a collage, and the "pigeon" caption
   followed its long description to a penguin. These are prompt-following failures, and R@1 0.90 counts them.
4. *Large flat areas get a stipple.* A castle on a grey cliff filled the rock with an irregular 1 px speckle that
   is neither the real's flat fill nor an ordered dither. A quiet night sky came out as near-empty horizontal bands.
5. *The palette is always full.* 60% of draws use exactly their budget and 3% use under 0.75 of it. Reals
   are a median 7 / 12 / 26 under caps of 8 / 16 / 32, so 26% sit under 0.75 of the cap. On "rich palette" prompts
   reals use 131 colours against our 64. `budget()` has noted this since DDO, and `NCOL_SCALE` was never measured.
   Colour count is visible to both critics, so per the parity rule it is a tell they will learn first. One draw
   tests it: hour 12 at NCOL_SCALE 0.8 / RICH 128, paired against hour 12 at 1 / 64 (`scratchpad/duo7.sh`). If
   it wins, the setting goes into DEPLOY and so into the rollout too, because ADT_DEPLOY calls the same budget().

Items 1-3 are the base's ceiling under a 2B LoRA at this data size, and no critic term reaches them cheaply. Items
4 and 5 are the medium: 4 is what W_NEAR and the orphan term aim at, and 5 is a budget setting.

# Raster at T 1.0, the copy-only rows, and queue50 (15:15)

previous: [Does ANY's training match its samplers? (owner, 2026-11-15
10:05)](01-does-any-s-training-match-its-samplers-owner-2026.md) · part 2 of [Coarse to fine, part 8: ANY against raster
(2026-11-15 afternoon)](../8-any-vs-raster.md)

**Raster v2 (`l2/last.pt`, ce 0.7659) at T 1.0 over three seeds** is the new noise bound. It replaces the two seeds
gap48 drew from the wrong checkpoint:

| seed | stat_gap | FD32 | clusters | sig_hit | struct |
|---|---|---|---|---|---|
| 0 | 0.208 | 20.95 | 0.800 | 0.375 | 0.635 |
| 1000 | 0.276 | 20.40 | 0.825 | 0.359 | 0.674 |
| 2000 | 0.178 | 20.68 | 0.750 | 0.383 | 0.689 |
| range | **0.098** | **0.55** | **0.075** | **0.024** | **0.054** |

stat_gap and struct_auc are far noisier than assumed (struct ±0.01 was wrong by 5x); FD32 and sig_hit are the steady
metrics. Against this range, at the same T 1.0:
- ANY gibbs ties raster on FD32 (21.0 against 20.4-21.0) and on struct (0.679, inside the range). It is better on
  stat_gap (0.099 against 0.178 at best) and slightly better on sig_hit (0.398 against 0.383 at best).
- ANY conf beats raster beyond the range on FD32 (18.1 against 20.4) and on sig_hit (0.484 against 0.383), at 117 s
  against raster's ~200 s.
- ANY remask+KEEP4 beats raster on FD32 (19.7) and reaches the top of its cluster range (0.85).

So the 14:15 call ("tie, L4 stays raster") compared ANY at T 1.0 with raster at T 0.95 (FD32 17.2), and temperature
moves FD32 by about 3. **The call is reopened** and decided at T 0.95: queue50 draws raster on three seeds and ANY's
gibbs, conf and remask+KEEP4 on two. If ANY's best arm beats raster at T 0.95 on FD32 and sig_hit beyond the range,
an ANY L4 is the plan from 12:35 (fork from l4s1/l4s2, `ANY_W=1 ANY_LAT=0.5`). Otherwise L4 stays raster.

**The neighbour table on the full corpus is far denser than its 20k sample.** The median cos is 0.940 to the 1st
neighbour (the sample said 0.863) and 0.899 to the 16th. **623,447 scenes (24%; 4.5% of v1, 25.6% of v2) have only
copies (cos >= 0.95) among their 16.** queue49's L2 SIGC gave those rows their own vector. The batch is half v1 and
half v2, so that is about 15% of training rows, reading back exactly what the neighbour scheme removes. *Fixed*: such a
row trains, and is evaluated, with no vector (`l2_ar.py`, `ce`). The 10% drop already trains that state. queue49's L2
SIGC was stopped 25 min in, and it is re-forked fresh from `l2/last.pt` into `scratchpad/l2sig2`, so the ret/own/zero
arms read a model that never saw its own vector. A wider table (k = 64) would give those rows a usable neighbour; it is
the follow-up if `zero` turns out to be much worse than `ret` on them.

**L4 condition probe, the rest.** At cfg 1.0 and T 1.0, with the scene's own vector, it scores stat_gap 0.772, FD32
31.6, clusters 0.350 and sig_hit 0.094, with cluster 27 taking 61 of 128 draws. The cfg 3.0 arm ran out of memory (the
doubled batch on 12 GB), so the question it was built for, whether a higher cfg breaks the flat-scene rut, is still
open. Rerun it at half batch beside the next L4 step; it is not urgent, since L4 SIGC trains and evaluates at cfg 3.0.
The L4 SIGC that queue48f started was stopped cleanly at step 49,650 (`l4s2/last.pt`, 14:19).

### ANY against raster at T 0.95: L4 stays raster (16:35)

queue50's first half (`logs/pad-job-queue50.log`), all on the same real 4 px layouts:

| arm | seed | stat_gap | FD32 | clusters | sig_hit | struct | draw |
|---|---|---|---|---|---|---|---|
| raster v2 | 0 | 0.180 | 16.75 | 0.850 | 0.367 | 0.563 | 196 s |
| raster v2 | 1000 | 0.189 | 15.75 | 0.850 | 0.422 | 0.561 | 206 s |
| raster v2 | 2000 | 0.144 | 17.50 | 0.800 | 0.391 | 0.564 | 193 s |
| **raster range** | | **0.144-0.189** | **15.75-17.50** | **0.80-0.85** | **0.367-0.422** | **0.561-0.564** | |
| ANY gibbs | 0 (final eval) | 0.213 | 19.7 | 0.775 | 0.406 | 0.611 | |
| ANY gibbs | 1000 | 0.224 | 19.14 | 0.775 | 0.430 | 0.610 | 327 s |
| ANY conf | 0 | 0.327 | 16.23 | 0.900 | 0.477 | 0.664 | 109 s |
| ANY conf | 1000 | 0.344 | 17.63 | 0.775 | 0.453 | 0.643 | 115 s |
| ANY remask+KEEP4 | 0 | 0.348 | 17.59 | 0.900 | 0.422 | 0.668 | 325 s |
| ANY remask+KEEP4 | 1000 | 0.395 | 18.18 | 0.825 | 0.469 | 0.676 | 318 s |

**The rule from 15:15 fails on FD32, so L4 stays raster and no ANY L4 is planned.** No ANY arm reaches below raster's
FD32 range: the best is conf at 16.23, inside 15.75-17.50. sig_hit does pass. Both conf seeds (0.453, 0.477) and remask
seed 1000 sit above raster's 0.422, so ANY conf's lead on sig_hit is consistent. ANY loses beyond the range on stat_gap
(0.21-0.40 against at most 0.189) and on struct (0.61-0.68 against 0.561-0.564). The struct gap is about 15 times
raster's spread, and struct is the sharpest tell found so far.

What the two temperatures say together:
- **Cooling helps raster far more than ANY.** From T 1.0 to 0.95, raster's FD32 goes from 20.4-21.0 to 15.75-17.5 and
  its struct from 0.635-0.689 to 0.56. ANY conf's FD32 goes from 18.1 to 16.2-17.6. The T 1.0 lead was ANY being less
  hurt by a hot sampler, not a better model.
- **The noise bound depends on T.** Raster's three-seed FD32 range is 1.75 at T 0.95 against 0.55 at T 1.0, while
  struct narrowed from 0.054 to 0.003. A bound measured at one temperature does not carry to another.
- ANY conf's sig_hit lead is real but bought with structure, and it draws in about half raster's time (109 s against
  196 s). It is not a reason to change L4's order. It stays a note for a later sampler step, if structure is ever
  matched.

**L2 SIGC (`scratchpad/l2sig2`) started cleanly.** The fork's only missing keys are `sigc.weight` / `sigc.bias` (none
unexpected), and training resumed at step 41,400 (621 min), so raster v2's 41,300 steps are kept. The card reads
100% and 186 W, 9.6 GB. On resume the first eval is due an hour after the fork (`last_eval = t_train`), at 680 train
min, about 17:00, and the ret/own/zero arms run on the first two evals. It reads against two gates:
- held-out *without the vector* more than 1% above *with*, or the vector is not read;
- `ret - zero` is the honest gain, and `own - ret` is the read-back.

TRAIN_S is 48,000 s, so L2 SIGC ends at 800 train min, about 19:40. Then L4 SIGC resumes from `l4s2/last.pt`.

## 17:27: L2 does not read the SigLIP vector, so L2 SIGC is cut short

The first eval (step 45,250, 680 train min, T 0.95) fails the condition gate. Held-out EMA loss without the vector
is 0.7619, the same as with it (+0.01%; raw +0.03%), against a 1% gate. The arms agree:

| arm | stat_gap | FD32 | clusters | sig_hit | struct |
|---|---|---|---|---|---|
| ret | 0.287 | 16.41 | 0.775 | 0.430 | 0.566 |
| own | 0.182 | 17.67 | 0.775 | 0.398 | 0.576 |
| zero | 0.190 | 16.22 | 0.775 | 0.367 | 0.540 |
| raster v2, 3 seeds | 0.144-0.189 | 15.75-17.50 | | 0.367-0.422 | 0.561-0.564 |

ret's FD32 and struct sit inside the range, and its stat_gap is worse. Only ret's sig_hit (0.430) is just above it,
from one seed. With an unread condition, that is draw noise. own shows no read-back, which is the same fact seen from
the other side. The likely mechanism is that L2's input, the 4 px layout, already carries what a 2,000-dim scene
vector says about the scene, so the zero-initialised bias gets no gradient worth following in 3,800 steps.

The run was stopped with `l2sig2/stop` at step 46,700 (it saved), and queue50 moved on to L4 SIGC at about 17:30. L4
did read its vector (own 0.47% in the probe, and the own-vector collapse), so the retrieval test belongs there. On
resume, L4's first eval runs all three arms. **Expect** ret to beat zero on sig_hit and clusters beyond the seed
range, with FD32 tied. **If ret beats zero**, L4 SIGC keeps training and later evals read ret only. **If ret ties
zero**, the vector buys nothing at deploy, so stop L4 SIGC and resume the raster L4 arm without it.

## 18:47: L4 SIGC ran out of memory at its first eval, and resumes as queue51

L4 SIGC trained from step 49,650 to about 53,900 (701 to 760 train min) and died at 18:29 in its first eval, before
any draw. The held-out loss reads 64 windows a batch, and with the REPA heads, SIGC and the trainer's own state
already on the card, that forward pass needed 768 MiB more than the 12 GB had. The cfg 3.0 draws at 32 a batch had
already run out of memory in the condition probe (15:15). `l4_ar.py` now reads the held-out loss at 32 windows a batch
(the same 512 windows, so the number is comparable) and draws 16 a batch, with `empty_cache()` before each eval.
Draw seeds follow the batch start, so the draws are a new seed set, not a repeat of earlier evals.

The card sat idle from 18:29 to 18:50. queue51 resumes `l4s2/last.pt` (saved 18:22, so about 7 min of training
lost) with queue50's settings unchanged. The first eval, with all three arms, comes an hour of train time after the
resume, at about 20:00. The gate and the follow-ups are those of 17:27.

## 20:15: L4 SIGC's retrieved vector fails, and L4 continues with the vector zeroed (queue52)

The first eval after the resume (`logs/pad-job-queue51.log`, about 812 train min) read the vector at 0.54% of
held-out loss (EMA) and the caption at 0.27%. All arms draw at T 1.0, cfg 3.0:

| arm | stat_gap | FD32 | clusters | sig_hit | struct | clip_fd32 |
|---|---|---|---|---|---|---|
| zero (no vector) | 0.573 | 32.10 | 0.500 | 0.156 | 0.692 | 14.77 |
| ret (nearest stored scene to the caption) | 0.628 | 32.12 | 0.375 | 0.133 | 0.746 | 14.65 |
| own (the bench real's vector, a read-back) | 0.699 | 33.79 | 0.325 | 0.125 | 0.739 | 14.88 |

**ret fails the 17:27 rule.** FD32 ties zero, and clusters, sig_hit, struct and stat_gap are all worse. The
mechanism is a train/deploy mismatch. Training gives each window its own scene's vector, so the model learns to
follow the vector closely. A retrieved vector sits at cos 0.804 to the bench real's own, against 0.719 for a random
other real. It names little more than "a scene", and following it closely only narrows the draws towards it. own
shows the same pull at full strength.

queue52 stopped queue51 with `stop_run.sh` and keeps `l4s2`'s weights. It trains and draws with the vector always
zeroed (`SIGC_DROP=1`, `SIGC_ARMS=zero`), so the zero arm continues. A database of 2.55M vectors (about 5.9 GB) is
in any case not a deployable condition. Before that, it runs rule 14's last point of ANY against raster: raster and
ANY conf at T 0.9, seeds 0 and 1000 (about 15 min). **Expect** raster to gain FD32 and struct again from 0.95 to 0.9,
and ANY conf to gain less. **If raster's curve sits at or below ANY's everywhere on FD32 and struct**, L4 stays raster
for good. **If the curves cross**, record at which variety, and leave the order question for when structure is
matched.

**Next for the vector (owner's question, 20:00).** A condition that is the same in training and at deploy:
- the crop's own SigLIP2 vector, not the whole scene's (training reads the scene's, the bench the crop's);
- degraded so it cannot be copied: noise, fewer dimensions, or a neighbour's vector (IC-GAN);
- at deploy, sampled from a small learned prior over those vectors (DALL-E 2), optionally from the text, so no
  database ships.

The noun head on the crop vector would give crop-true nouns for the 94% of rows with no caption. The first step is
to time SigLIP2's cost per training sample on the card.

This plan is withdrawn: deploy has no image to degrade. [Part
3](03-t-0-9-closes-the-curve-and-l4-conditions-on-the-crop-s-nouns-20-30.md)
has why, and the nouns run built instead.

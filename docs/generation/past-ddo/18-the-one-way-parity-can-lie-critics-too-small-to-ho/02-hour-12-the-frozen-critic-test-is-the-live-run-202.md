# Hour 12: the frozen-critic test is the live run (2026-10-31)

previous: [The one way parity can lie: critics too small to hold every tell
(2026-10-30)](01-the-one-way-parity-can-lie-critics-too-small-to-ho.md) · part 2 of [The one way parity can lie: critics
too small to hold every tell (2026-10-30)](../18-the-one-way-parity-can-lie-critics-too-small-to-ho.md)

Hour 12 was the first hour on ADT_DEPLOY rollouts (steps 6,064-6,233). Hour-means of the critics' running accuracy,
per restart segment, from `logs/pad-job-duo.log`:

| segment from step | acc_sig | acc_pix | share of steps SigLIP trained | pixel trained |
|---|---|---|---|---|
| 4072 | 0.888 | 0.862 | 0.00 | 0.07 |
| 4432 | 0.882 | 0.895 | 0.00 | 0.02 |
| 4767 | 0.870 | 0.902 | 0.00 | 0.00 |
| 5398 | 0.883 | 0.844 | 0.00 | 0.12 |
| 5583 | 0.872 | 0.881 | 0.00 | 0.00 |
| 5824 | 0.910 | 0.911 | 0.00 | 0.00 |
| **6063 (ADT_DEPLOY)** | **0.871** | **0.829** | 0.08 | 0.13 |

The pixel critic's 0.829 is the lowest of the seven, about two segment-SDs (~0.025) under the earlier mean. It is not
yet read as the generator learning faster. The drop from 0.95 to 0.77 came in the first ~40 steps, too few for the
LoRA to move much, and it is the moment the fakes changed: the critic was fitted on the old rollout's fakes and was
first shown deploy's cleaner draws then. Segment 5398 has the same shape with no change of path (0.92 -> 0.79,
mean 0.844). SigLIP's 0.871 is inside its earlier range (0.870-0.910).

That means the planned frozen-critic test was dropped. With accuracy over DUO_ACC's 0.8 the live run's critic does
not step, and duo_gate is 1, so the pull is full: that *is* the test. Hours 9-11 already ran it for the old path for
~2,000 steps on SigLIP (stepped on 0% of them), and accuracy did not fall. On the old path the generator did not learn
SigLIP's signal. Hours 13+ answer the same question for ADT_DEPLOY at no extra cost.

The owner's reading of a flat SigLIP is sequential: the generator may be closing the pixel critic's tells first, and
the two critics overlap, so SigLIP can move later, once the pixel critic is beaten. That fits ADT_DEPLOY's hour, but
not hours 9-11, where neither critic fell. The adaptive weight fixes each term's gradient *norm* at w x MSE's, so the
LoRA does not choose a critic by strength. What decides which tell closes first is the *directions*: SigLIP's pull
against the pixel critic's and against MSE's. From hour 13 the step log carries those directions on every fourth G
step: `cos_ps` (SigLIP's LoRA gradient against the pixel critic's), `cos_sm` and `cos_pm` (each against MSE's). The
rule, written before the result, now has three cases:

* both critics flat over 0.8 and neither training: nothing is learned on this path either, so raise the pull
  (W_SIG/W_PIX 0.3 -> 1.0, or ADT_K);
* the pixel critic beaten (near 0.8 and training again) while SigLIP stays flat, with `cos_ps` > 0: the overlap the
  owner describes, so keep training and re-read once the pixel critic sits near chance;
* the same, but with `cos_ps` or `cos_sm` clearly negative: SigLIP's tell is fought by the other terms and will not
  close by waiting, so W_SIG goes up on its own.

**Hour 12's bench: worse than hour 11 on both judges.** Scene128, deploy preset, paired on the same prompts and seeds:

| arm | pixel AUC | SigLIP AUC | R@1 | dither | paired against | d pixel | d SigLIP | d R@1 |
|---|---|---|---|---|---|---|---|---|
| hour 12 | 0.654 | 0.669 | 0.867 | 0.292 | hour 11 | +0.049 [+0.017, +0.081] | +0.038 [+0.013, +0.065] | -0.031 [-0.086, +0.016] |
| hour 12, NCOL_SCALE 0.8 / RICH 128 | 0.620 | 0.660 | 0.875 | 0.187 | hour 12 | **-0.049 [-0.081, -0.019]** | -0.009 [-0.023, +0.004] | +0.008 [-0.016, +0.039] |
| hour 12 on the agree prompts | 0.655 | 0.666 | 0.891 | 0.381 | hour 12 | -0.013 [-0.054, +0.026] | -0.003 [-0.045, +0.038] | +0.023 [-0.031, +0.078] |

The palette scale wins on the pixel critic at no cost elsewhere, so `NCOL_SCALE 0.8` / `RICH 128` are in DEPLOY from
hour 13's draw on, and in the rollout from hour 14's run (hour 13's process had already read the preset). The agree
prompts move R@1 by +0.023 with an interval that includes zero and a +-0.05 half-width: on 128 prompts the bench cannot
tell title/description conflict from the fallback-to-a-neighbour failure, so that question stays open, not answered.

The hour-12 regression is the first hour on ADT_DEPLOY rollouts with both critics frozen above DUO_ACC's 0.8 the whole
hour (n = 0): a full pull from critics that no longer learn is a fixed target the LoRA can overfit, and side by side the
draws gain speckle and busier detail on flat areas (failure mode 4) without any new break. One hour is not a trend.
Hour 12's weights are kept as `h12_last.pt`; hour 11's are gone, because the hourly runs stopped on the hour, before the
in-loop `s{h}h.pt`, and only `last.pt` carried them (fixed: each run now writes its `s{h}h.pt` at its end). The rule
for hour 13, written before it: its draw is paired against hour 12 at NCOL 0.8 (the same preset). If it is worse
again on both critics, the ADT_DEPLOY hours are drifting rather than noisy, and hour 14 starts from `h12_last.pt` with
the critics stepping every G step (DUO_ACC's upper bound lifted) instead of running the prompt terms on a drifting base.
If it is level or better, hour 12 was noise and the schedule stands.

**Hour 13: level with hour 12, and case 1 of the rule.** Paired against hour 12 at the same preset (NCOL 0.8):
pixel +0.010 [-0.017, +0.038], SigLIP +0.014 [-0.011, +0.040], named stats -0.030 [-0.061, -0.000], R@1 +0.016
[-0.031, +0.062]; absolute 0.635 / 0.674 / R@1 0.891, CLIP draw - real -0.0052 [-0.0126, +0.0018]. So hour 12 was
not the start of a drift and the weights carry on. The critics: SigLIP ~0.92 and trained on 2% of steps, the pixel
critic 0.75-0.91 and trained on 12%; on the 8 logged direction samples `cos_ps` +0.07, `cos_sm` +0.00, `cos_pm` -0.05
(each sample spans -0.29 to +0.08). The pulls are near-orthogonal, neither fighting nor helping, and neither critic is
caught. That is case 1: nothing closes by waiting, so the pull goes up. Hour 14 was stopped six minutes in and
restarted from hour 13 at W_SIG = W_PIX = 1.0 (adaptive weight fixes each term's gradient norm at w x MSE's, so this is
3.3x the pull), with the prompt terms each moved back an hour (W_TXT from 15, W_MAT from 16) so each change is read
alone. Yardstick: hour 14 against hour 13, both critics' AUCs paired, and the live accuracies falling under 0.8.

**Hour 14 at 3.3x the pull: level again.** Paired against hour 13: pixel +0.008 [-0.021, +0.040], SigLIP -0.014
[-0.040, +0.012], named +0.020 [-0.008, +0.047], R@1 +0.031 [-0.008, +0.078]; absolute 0.651 / 0.660 / R@1 0.922, CLIP
draw - real -0.0051 [-0.0124, +0.0017]. The live critics moved the way case 1 wanted but not far: SigLIP's accuracy
0.92 -> 0.88 and trained on 7% of steps (2%), the pixel critic 0.83 on 12%, neither under 0.8. So the bigger pull
neither hurt (orphans flat at 0.10 against the reals' 0.063) nor closed either judge by more than ~0.04 AUC, the bound
on both diffs. The schedule goes on unchanged: W_TXT from hour 15, W_MAT from 16.

**Text in the draws, the baseline before the prompt terms** (`probes/draw_text.py`, RapidOCR boxes as in
objects_text, on the 128 bench prompts, none of which quotes text). The reals carry legible text in 20/128 [0.098,
0.231]; hour 13's draws in 9/128, hour 14's in 6/128, paired draw - real -0.109 [-0.180, -0.039]. CLIP draw - real on
hour 14's 122 text-free draws is -0.0052 [-0.0123, +0.0016], the same as on all 128. So today the generator writes
*less* text than the data, and none of its prompt alignment comes from lettering. The gaming read for hours 15-16 is
the draws' text rate climbing past the reals' 16%, or CLIP on text-free draws falling behind CLIP on all of them.

**Hour 15, W_TXT on: level, and no lettering.** Against hour 14: pixel +0.003 [-0.025, +0.030], SigLIP +0.015
[-0.005, +0.035], named +0.030 [+0.005, +0.057], R@1 -0.008 [-0.039, +0.016]; absolute 0.670 / 0.675 / R@1 0.914.
CLIP draw - real -0.0041 [-0.0112, +0.0027], CLIP R@1 0.555 (hour 14 0.461, unpaired). Text in 8/128 draws (reals
20/128), CLIP on the 120 text-free -0.0027, so the hinge bought nothing through lettering. `txt_gap` averaged -0.004:
the fakes were already level with their reals on most steps, which is why the hinge (zero once level) moved little.

**Hour 16, W_MAT on: the first gain since hour 11.** Against hour 15: pixel -0.003 [-0.037, +0.033], **SigLIP -0.035
[-0.061, -0.011]**, **named -0.042 [-0.071, -0.014]**, R@1 -0.008 [-0.047, +0.023]; absolute 0.639 / 0.640 / R@1 0.906,
the lowest SigLIP AUC of the run beside hour 11's 0.632. CLIP draw - real -0.0022 [-0.0094, +0.0049], R@1 0.562; text
in 9/128, CLIP on the 119 text-free -0.0007. The matching critic sat at 0.55 accuracy and trained on every step it was
offered (its acc never reached DUO_ACC's 0.8), `mat_r` 0.86. Why a prompt critic moves the text-blind SigLIP judge is
not settled: the likeliest reading is that a draw has to look like *its* subject's reals, which are narrower than the
corpus SigLIP compares against. The dither-following rho fell 0.273 -> 0.099, about 1.5 standard errors at n = 128
(rho's SE ~0.09), so it is watched, not acted on. Hours 18-21 follow 17 with every term on (driver12).

**Hour 17 gave back hour 16's gain.** Absolute 0.628 / 0.616, CLIP draw - real -0.0046 and R@1 0.555. Against hour 15,
SigLIP -0.059 [-0.093, -0.027]; against hour 11, -0.015 [-0.052, +0.024], so it is level with the start of the critic
run. Pixel has no trend over hours 11-17. Text shows up in 11/128 draws against 20/128 reals, so nothing is gamed
through lettering.

**Colour twins are merged in `finish()` at dE 3 (TWIN, deployed 2026-11-01).** k-means leaves palette entries closer
than dE 3 (CIELAB). They draw thin contour networks across flat areas (qual17's zoom sheet). Merging each
complete-linkage
cluster into its commonest member invents no colour. Re-finishing hour 17's draws, paired against the unmerged ones:

| dE | pixel | SigLIP | named | median colours |
|---|---|---|---|---|
| 3 | -0.012 [-0.052, +0.027] | **-0.009 [-0.017, -0.002]** | **-0.076 [-0.118, -0.039]** | 48.5 -> 26 |
| 2 | +0.003 [-0.030, +0.036] | -0.004 [-0.009, +0.002] | **-0.047 [-0.072, -0.023]** | 48.5 -> 28.5 |
| 2, dither prompts held | +0.013 [-0.025, +0.048] | -0.004 [-0.010, +0.001] | **-0.044 [-0.068, -0.022]** | |

Reals have a median of 34.5 colours. The bench's dither rho fell 0.247 [0.064, 0.411] -> 0.091 [-0.089, 0.273], and
the cause is not lost dither. Dither the prompt asked for rose (mean 0.0106 -> 0.0190 against the reals' 0.0588). So
did unasked dither (0.0031 -> 0.0147 against the reals' 0.0042): the drawings' dark backgrounds already carry checkers
of near-identical shades, and once merged they count as exact checkers. A zoom shows no change by eye. Holding dither
prompts out of the merge took rho to -0.004, so the hold is not deployed. The excess unasked texture is the drawing's,
not the merge's.

The merge is the last step of `finish()`, so the hourly draw and `rollout_deploy` (which scores `ps.finish` through
a straight-through estimator) both see it. Both critics judge the finished image. Draws from hour 18 on are therefore
compared against `s128_duo_17h_twin3`, not plain hour 17.

**Hour 18: level unmerged, worse merged.** Hour 18 still trained without the merge. Unmerged against hour 17: pixel
+0.001 [-0.045, +0.044], SigLIP +0.001 [-0.025, +0.028], named -0.019 [-0.048, +0.010]. Both re-finished at TWIN 3
(`s128_duo_18h_twin3` vs `s128_duo_17h_twin3`): **pixel +0.046 [+0.008, +0.085]**, SigLIP -0.000 [-0.025, +0.026]. So
the merge's pixel effect is not stable across checkpoints: -0.012 on hour 17's draws, about +0.033 on hour 18's.
Hours 19-21 are the first to train with the merge in the critics' view, and they read against merged draws. Text
shows in 9/128 draws against 20/128 reals. Hour 19's first run crashed on a three-argument `ps.finish` call from an
uncommitted dither-hold edit, which was live when it started. duo3.sh's fallback then set MAT_FROM=99, so **hours
19-21 run without W_MAT**, a with/without read against hours 16-18.

Throughput: about 180 steps an hour since hour 11 (~20 s a step), so ~90 generator updates an hour at ADT_G 2.
Each step pays a full deploy draw (25 DPM++ steps x 3 guidance forwards, ~16 s of a deploy draw's time), but only
every second step uses it for the generator.

### Contradicting short and long prompts: retrieval, not the captioner (2026-11-01)

A bench prompt is a title plus a description, and the description is a retrieved neighbour's florence2 caption
(`plan_prompts.py retrieve`). On `scene128_retr`, 90/128 descriptions name a noun the title contradicts
(`caption_conflict.agrees`). Pooled over hours 15-17, R@1 on those prompts is -0.095 [-0.175, -0.013] against the
agreeing ones. 14 of hour 17's 16 misses are conflicts, and each draws the description: pigeon/penguin, crystal tree/
rocks, robots/Mario, tennis at night/sunset, dragon/night sky, skeleton/cave. The model follows the long prompt.

Better Qwen3-VL captions would not fix this. The conflict exists because the description belongs to a *different
image*. A perfect caption of the neighbour still describes the neighbour. Training captions are already gated the
same way: since DUO hour 5 the plan uses florence2 only where it agrees with the title, else noun tags. Re-captioning
the corpus with Qwen's long descriptions costs ~4 h of card, and an invention-rate check has to come first. It buys
nothing against this failure. At deploy the fix is the planner: agree retrieval (`scene128_retr_agree`, AGREE=20,
which on hour 12's draws scored R@1 0.878 against 0.844 on the 90 conflict prompts), or a title-only or LLM-written
description. It costs no card, so training continues.

### A prompt term, and what prompt following already is (2026-10-31)

Neither critic sees the prompt, so MSE was the only term tying a draw to it, and a fully adversarial run (the owner's
question) would be free to ignore prompts. The cheap prompt term reuses what DUO already runs: SigLIP2's image tower,
plus its base text tower on the title (on the CPU, ~0.1 s a G step), scored as cosine.

Before choosing its form, the gap was measured with two judges, each as draw - real for the same title:

| | SigLIP2 (bench, pixel_nouns text) | CLIP B/32 (`probes/prompt_clip.py`, independent) |
|---|---|---|
| hour 11 | -0.0051 [-0.0118, +0.0013] | -0.0034 [-0.0105, +0.0036] |
| hour 10 | -0.0041 [-0.0108, +0.0024] | -0.0053 [-0.0124, +0.0015] |
| hours 3-8 | -0.0043 to -0.0061, every CI across 0 | |

On average the draws already match their titles as well as the reals do, within ~0.012 of SigLIP cosine. That is a
thirteenth of the spread between an image's own title (0.168) and another prompt's (0.013). So the term's work is
the tail, the individual misses (Buzz Lightyear, the pigeon), not the mean.

The form is therefore a **hinge to the prompt's own real**, the same shape as orph and near: the loss is
cos(real, title) - cos(fake, title) while the fake trails, and nothing once it is level (`W_TXT`, 0.3 x MSE's gradient
like the other terms). The alternative was plain CLIP guidance (maximise the cosine). That is frozen and unbounded,
and its known game is writing the subject's name into the image. SigLIP reads text, and glyph soup is already hour 11's
commonest tell, so the uncapped form would pay for exactly that failure. With the hinge, a draw gains nothing by
being more on-prompt than its real.

The bench's R@1 and cos read the same image tower, so they could score that game as prompt following. The hourly bench
now adds CLIP B/32's draw - real (it shares neither tower). The check is that prompt-following gains show on CLIP as
well as on SigLIP. A SigLIP gain with CLIP flat is the game. Checked on the CPU: the text vectors equal
`embed.query_text`'s (cos 1.000), 12 reals score 0.168 against their own titles and 0.013 against the others (R@1 0.83),
and the gradient reaches the drawing.

On from hour 14 (`scratchpad/duo3.sh` TXT_FROM), so hour 13 stays a clean read of the critics' gradient directions.

### A critic that reads the prompt, from hour 15 (2026-10-31)

The owner asked for the retraining version now rather than after the hint term: a fixed scorer can be gamed, and a
critic that is retrained on the fakes stops paying for whatever game it is shown. `W_MAT` is a projection discriminator
(Miyato & Koyama 2018, the conditioning StyleGAN-T's and GigaGAN's discriminators use). It has two small heads: one on
SigLIP2's pooled image vector, which comes out of the SigLIP critic's own forward pass, and one on the generator's own
text states for the caption, averaged over tokens and layers. Those are the vectors the generator is conditioned on,
already encoded every chunk, so the text costs nothing and has no 64-token limit. The logit is relative,
d = s(x, t) - s(x, t'), with t' a random other caption from the chunk:

- **No text-blind tells.** Any part of the score that ignores the caption cancels, so this critic cannot relearn the
  SigLIP critic's tells, and its pull on the generator is alignment only.
- **It must read the caption.** A real reads real only if it beats a wrong caption. That is GAN-INT-CLS's
  mismatched-real negative without a third class. `mat_r` in the log is the share of reals that do.
- **No pull while draws align.** The DUO_ACC controller gates it like the other two critics. Draws that align as well
  as reals hold it at chance, and then it pulls nothing.

It has its own optimiser and checkpoint key, so resuming the other critics is unchanged. A run that dies with it on
reruns the same hour without it (`duo3.sh` MAT_FROM). It needs a second backward through SigLIP on each G step, which
W_TXT already pays.

It is read on the same yardsticks as W_TXT: CLIP B/32's draw - real, and R@1, on hours 15 and 16 against hour 14.
The log shows whether it learns the caption at all (`mat_r` well above 0.5) and whether it catches fakes (`acc_mat`).
If `mat_r` stays near 0.5, pooled vectors are too coarse. The next step is then cross-attention from the caption's
tokens to SigLIP's patch tokens, which can see where things are ("on the left").

# § 14bi. The image tower's kill-gate: the margin moves 40.0% -> 26.7%, and the leash is what makes it affordable (2026-09-08)


Entry 1's image half, run twice on the card. Both runs adapt the vision tower
of `emb_pixel` on `variants` pairs; they differ only in `DRIFT`, the weight of
the anchor to the frozen base embedding.

| | tagAUC | capAUC | violating (1.2k bg) |
|---|---|---|---|
| baseline (`emb_pixel`) | 0.9197 | 0.9922 | 28-29% |
| `drift=1` step 250 | 0.9085 | 0.9901 | 11.3% |
| `drift=1` step 500 | **0.8807** | 0.9838 | 10.0% |
| `drift=1` step 750 | 0.8829 | 0.9844 | 11.3% |
| `drift=4` step 180 | 0.9123 | 0.9912 | 12.0% |
| **`drift=4` step 420** | **0.9094** | 0.9908 | **10.7%** |
| `drift=4` step 600 | 0.9103 | 0.9909 | 12.7% |

**The leash is the whole difference.** Both runs reach the same floor - nothing
below ~11% is available at either setting - but `drift=1` pays 0.039 of fine
grain for it and `drift=4` pays 0.010. That is § 4's regression reproducing
exactly where § 4 said it would, and being bought off rather than avoided. The
caption gain the text run bought is intact throughout (0.9922 -> 0.9908).

**The in-loop number is not the entry's number.** `finetune.margin` scores
against a 1,200-image background because that is what fits between two chunks
of gradient, and a violation rate falls as the background shrinks. Re-measured
live under both models at corpus scale (`probes/imgmargin.py`, 150 reserved
families, 11,001 background):

| | violating | margin p10 | margin p50 |
|---|---|---|---|
| `siglip2` | **40.0%** | -0.0380 | +0.0100 |
| `emb_pixel_img` | **26.7%** | -0.0225 | +0.0189 |

40.0% against § 14ba's 42% is the two probes agreeing, which is the check that
the setup is the same one. So the real gain is **a third of the violations, not
the two-thirds the training loop reports** - and that gap is the metric's
background size, not the model.

**Three silent bugs, one shape.** Each returned a plausible number rather than
an error, and each was a wrong *population*:

* SigLIP's `logit_scale` 118 / bias -12.7 are image-text numbers. Image-image
  cosines here sit at 0.79, so **97% of the loss fell on ordinary unrelated
  pairs and exactly 0.000 on the positives** - a gradient that collapses the
  space. `PAIR_SCALE/PAIR_BIAS = 40/-38` puts the boundary at cos 0.95.
* `marginset`'s background was `ORDER BY random()`, which sqlite cannot seed:
  the same untrained model read **29.3% and 28.0%**. Seeding a permutation was
  not enough either, because `clean_path` is still being filled and the list
  being indexed grows underneath it. A fixed slice of the id space is stable
  against both.
* `probes/imgmargin` first drew its background with `ORDER BY id LIMIT n`, which
  is the oldest ingest and one source. It read **2.7% violating on stock
  siglip2** - a verification that makes the untrained model look already fixed.

**What is not measured, and it is the entry's actual claim.** The margin is a
proxy. "One model improved is eleven stages improved" needs a *stage* to move,
and none has been asked: `dupes`, `neighbours`, `notpix` and `align` all still
run on `emb_image`. The cheap next question is `pad bench embed
siglip2,pixel_img` - 500 images, and unlike § 14ax's attempt it can actually see
this run, because this one moves the vision tower. Nothing should be re-embedded
before a stage-level number exists: the cutover is ~4.7h plus five thresholds
(`notpix`, `dupes`, `outliers`, `groups.sheetness`, `align.GATE`) re-read.

**The run, exactly.** `emb_pixel_img` is `drift=4`, best checkpoint **step
420** of 600:

    ./gpu-job.sh imgdrift .venv/bin/python -m pad finetune --image \
        --limit 14400 --batch 24 --val-every 60 --drift 4.0

(`--val-every` was a step count and is gone: the run evaluates on a clock now,
`--eval-min`, so 60 steps at 4.0 s/step is `--eval-min 4`.)

66,741 available pairs, 4,018,176 trainable params (0.35% of 1.14B), lr 2e-5 on
OneCycle, **4.0 s/step** with the card at 100% and 197W of a 200W cap - so the
whole gate, both runs plus two verifications, was under three hours of card.
`--limit` is not optional there: it is what bounded the window. It is also what
sends the merged model to **`emb_pixel_img-smoke`**, because `outdir` treats any
limit as a smoke run (deliberately - a 50-step smoke once landed on the real
4,061-step model). The model was moved into place afterwards; a full-epoch run
would not need that, and nothing else in the repo reads the `-smoke` name.
`embed.IMAGE_MODELS` carries `pixel_img` so `pad bench` and `pad embed` can
address it, and it is a separate entry from `pixel` on purpose: `pixel` is
`--freeze-image` and its vision weights are bit-identical to siglip2, which is
what keeps 1.03M stored vectors valid.

Two smaller things the runs left behind. Both runs wrote checkpoints into one
`CKPT` directory as `img<step>`, and only avoided overwriting each other because
250/500/750 and multiples of 60 do not collide. And the selection rule's flat
0.01 tolerance let step 420 displace step 180 by taking 1.3 points of margin for
0.0029 of tag AUC, which is not a trade anyone would make deliberately.

**The CPU half of the refill is done too, in one detached job on cores 8-19
while the card trained.** `pad variants` re-signed the 222,804 rows whose
signatures the pass dropped, `pad variants --group` rebuilt both relations from
them - **copy 25,206 groups / 70,637 images, variant 29,616 / 333,894**,
against 55,285 families over 393,127 images before the repair, so the family
structure survived a fifth of the corpus changing pixels - and `pad outliers`
re-measured every dropped `stats` row. All three pending sets are back to 0.
What is left is the card's: **216,887 images to re-embed** and the captioners
behind them.

`probes/repair_changed.py` is the join, and the id list it writes is what the
caption retirement was given.

And the view that started this reads correctly now. The top of `/outliers` on
`dom_share` is 24 images of a small dark sprite on a large flat field - which
is what that axis says it means - instead of 24 blank derived PNGs.

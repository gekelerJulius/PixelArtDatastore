# § 14ax. Entry 1's second run finished a day ago, is 0.001 *below* the first, and the bench its own entry prescribes cannot see it (2026-09-07)


The run TODO called "entry 1's second epoch" started 2026-09-06 00:5x and
finished at **04:09 the same night**, and nothing collected it. Three things
came out of collecting it a day late, and the smallest of them is the number.

**It was not a second epoch.** `finetune.train` loads `embed.IMAGE_MODEL` -
base SigLIP2 - every time, so this was a *retrain on a bigger pair set*, not a
continuation. The evidence is in its own log: `baseline capAUC 0.9612 tagAUC
0.8761`, identical to four places to run 1's baseline, which is base SigLIP2
and not `emb_pixel`. Calling it an epoch is what made `capAUC 0.9916` read as
progress.

**The extra pairs bought nothing measurable.** 1,081,267 candidates scored,
**405,918 survive** `rank >= 0.9` and the cap of 8, against run 1's 194,937 -
2.08x, which is `hf:lpc-4view`'s per-image captions arriving (entry 11 was
right that they were the missing text, § 14m). Early-stopped at step 5500/8456
on patience 4, so it converged by its own rule rather than being cut off:

| run | pairs | capAUC | tagAUC |
|---|---|---|---|
| base SigLIP2 | — | 0.9612 | 0.8761 |
| 1 (§ 4b) | 194,937 | **0.9926** | **0.9156** |
| 2 (2026-09-06) | 405,918 | 0.9916 | 0.9128 |

**-0.0010 caption AUC and -0.0028 tag AUC**, on the same 800 held-out
`knownworld` images with the same seed. That is not "no difference" until it
has a bound: the run's own last six validations wobble by ±0.0006 on both
metrics, and an AUC over 800 pairs carries a standard error near 0.003, so the
two runs are **equivalent within ±0.003 caption AUC** - a tenth of the +0.0304
the fine-tune itself is worth, and a thirteenth of its +0.0367 on tags. Doubling
the pairs from the same source distribution moved this model by at most a tenth
of what training it at all did.

**The yardstick in entry 1 was the wrong instrument, and § 14ae had already
said so in one line.** The entry reads "`pad bench embed siglip2,pixel` first,
because it embeds its own 500 images". Run with `--freeze-image` the image
tower does not move, so that bench is scoring the same vectors twice. Measured
both ways, on the E-cores beside a live pipeline:

| model | cat@1 | cat-mAP | fam@1 | fam-mAP |
|---|---|---|---|---|
| siglip2 | 0.186 | 0.250 | 0.310 | 0.397 |
| pixel | 0.190 | 0.249 | 0.316 | 0.400 |

...and the weights say where even that 0.004 comes from. Against the base
checkpoint, **all 448 vision tensors differ and none by more than 0.0039
relative** - which is exactly bf16's 2^-8, the dtype the merged model is saved
in - while **108 of 438 text tensors** are adapted, some by orders of
magnitude. So the image tower is unchanged as promised, the bench delta is two
images of 500 changing rank under save-dtype rounding, and **the only honest
verdict on a `--freeze-image` run is `finetune.validate`'s two AUCs**, which
the training log already prints for free. 20 minutes of E-core to learn what
one `torch.equal` over the safetensors answers in seconds.

**And `align` has been running on it since 04:09.** `align.MODEL` is `"pixel"`,
and `align` computes its text vectors live rather than reading `emb_text`, so
every score written since that night came from run 2's text tower against a
`GATE` (0.109) calibrated on run 1's. On the bound above, nothing is owed a
re-score - the towers are equivalent within the metric's resolution - but the
gate is a threshold on a cosine whose text side was replaced without anyone
deciding to replace it. Re-reading it is § 4c's two AUC curves, which is CPU.

Repro (no card at any point):

```bash
grep -E 'baseline|capAUC|pairs survive' logs/pad-job-entry1.log
taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
  .venv/bin/python -m pad bench embed siglip2,pixel
```

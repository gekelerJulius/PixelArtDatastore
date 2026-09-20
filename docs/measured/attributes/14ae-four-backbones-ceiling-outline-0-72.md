# § 14ae. Four backbones, one ceiling: `outline` is 0.72-0.75 whatever the vectors are (2026-09-06)


§ 14ad left one question open - is 0.717 the key's limit or SigLIP2's? - and it
is answerable without a card and without a label. All four registered image
models scored on the same 92 rows, same grouped folds, same probe. **The
pipeline held the GPU at 92% throughout**; `PAD_DEVICE=cpu` on cores 8-19 did
110 images per model in 4-8 minutes.

`outline`, n=92, majority 0.543:

| features | acc | McNemar vs majority | AUC |
|---|---|---|---|
| `naflex` (stored) | **0.750** [0.649, 0.834] | 30/11, p=0.004 | 0.757 |
| `siglip2` (stored) | 0.717 [0.614, 0.806] | 29/13, p=0.020 | 0.789 |
| `pixel` (entry 1's merge) | 0.717 [0.614, 0.806] | 29/13, p=0.020 | 0.788 |
| `dinov3` | 0.707 [0.602, 0.797] | 28/13, p=0.028 | 0.766 |
| `dinov2` | 0.620 [0.512, 0.719] | 24/17, p=0.349 | 0.635 |

**Paired, none of the top four separates from another.** naflex vs siglip2
differ on 13 of 92 rows, McNemar 5/8 p=0.581; naflex vs dinov3, 22 rows, 9/13
p=0.523; siglip2 vs dinov3, 23 rows, 11/12 p=1.000. Only dinov2 is beaten, and
only by naflex (9/21, p=0.043). Three architectures, two pretraining objectives
and 384px-square against native-aspect all land in the same three points, so
**~0.75 is the ceiling of a linear probe on a frozen backbone here, not a
property of SigLIP2**. Take `naflex`: it is top of the table, it is already
stored for the whole corpus, and it costs nothing to switch to.

**`pixel` is identical to `siglip2` by construction and this was a wasted 7
minutes.** cos(siglip2, pixel) is **p50 0.9999, min 0.9995** over the 92
images, and the two probes agree on every single row. `pad finetune` ran with
`freeze_image`, for the reason the comment at `finetune.py:329` gives - the
image tower was the whole of the tag regression - so entry 1 adapted the *text*
tower and `emb_image` is deliberately untouched. **An image-side probe can never
see an entry-1 improvement.** The check is one cosine, and it should be run
before any future "does the fine-tune help X" question that reads image vectors.

**`dither` and `edges` are blind on all four.** dither AUC 0.420-0.462 and edges
0.330-0.589, every one of them straddling or below chance. That is no longer one
model failing: four backbones, including two self-supervised ones with no
language objective to be invariant *for*, cannot see anti-aliasing or dithering
in a pooled global vector. The deterministic `checker_ms` (AUC 0.772) beats all
of them on `dither` by a wide margin, and it is 4 numbers of numpy.

Repro:

```bash
taskset -c 8-19 env PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
  .venv/bin/python probes/probe.py naflex siglip2 dinov3 dinov2
env PYTHONPATH=$PWD .venv/bin/python probes/probe_cmp.py outline naflex siglip2 dinov3
```

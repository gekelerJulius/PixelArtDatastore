# How to measure on this corpus, and how to run the measurement

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 5. How to measure this stuff

Rules that cost a wrong conclusion each.

**Draw negatives from the same kind.** Scoring a style tag against a random
*object* tag measures genericness, not style: stock SigLIP2 "scores" 0.9647 on
style tags whose whole vocabulary is `pixel art`, `pixel art sprite`,
`24x24 pixel art sprite`. Same-kind negatives put both models near chance.

**Negatives must come from the same pipe as the positives.** Scoring `notpix`
against the clean dataset slices returns AUC 1.0000 — and so does
`pixel_scale` + `n_colors` with no embedding at all, because those are pristine
16x16 PNGs and the negatives are large reddit JPEGs. That measures the ingest
path. Rescored against `reddit:PixelArt`, the same prompt list scores 0.92–0.95
and the number means something (§ 4e).

**Hold out the axis you will generalise over, not a random fold.** A logistic
probe over `emb_image` beat the zero-shot prompt list on every 5-fold split and
lost on half the classes when the whole class was held out (§ 4e). Each
negative class was one subreddit, so a random fold let it learn the subreddit.
The question was never "another image from these three sources"; it is "the
next contaminant nobody scraped".

**A label set assembled by keyword is not a label set.** § 4d's screenshot-vs-
sprite AUC took the 40 `gt-opus` subjects matching photo/screenshot/render/ui
words as negatives; they read `gameboy screenshot`, `tileset screenshot`,
`character preview ui` — all pixel art. Read the labels, all of them if there
are only 40. The tower-vs-tower comparison survived; the absolute number did
not.

**Band tags by document frequency (0.5–20%).** `general` is on 2,140 of 2,142
held-out images and `solo` on 2,111 — a negative drawn from the head is usually
true of the image too.

**Cluster-bootstrap by image.** An image's twelve tags are not twelve
independent trials, and the entire read of run 1 turned on whether a delta's CI
crossed zero.

**Label noise attenuates, it does not flip.** Two evals of the same quantity
gave −0.018 and −0.070; the direction was the finding, the magnitude was the
label quality. Prefer the clean small set for size, the noisy large one for
direction, and never quote one alone.

**pixelgpt's GT is a generation prompt, not a description.** `meta` carries
`caption_normalized` plus a taxonomy family/category, so a mismatch may be the
generator failing to render the prompt: `7569` is `"juice box home"`, family
`05_food_and_drink`, and reads as a carrot to two independent captioners.
knownworld's 144 known-subject sprites are the cleaner anchor.

**Composite transparency onto mid-grey, never white.** Four of 20 knownworld
sprites are pure white on alpha; composited onto white they are invisible, and
three models independently reported "blank image". Check anywhere the pipeline
flattens alpha.

**`bench.embedders` embeds its own images**, so `pad bench embed` and a
held-out AUC cost minutes and need no `emb_*` table. The corpus-wide `pad embed
<model>` pass (~5h) is only worth paying once a verdict is good.

## 6. Running experiments

**Detach every long job** with `./gpu-job.sh <name> <cmd>` — a plain background
child dies with the session's process group and `nohup` does not help. See
CLAUDE.md.

**Validate in-loop, checkpoint, early-stop.** `finetune.train` now scores
held-out caption AUC and single-word AUC every `--val-every` steps, saves the
adapter (32MB, not the 2.2GB merge), early-stops on patience and merges the
best step *by fine grain* — selection on loss or on caption AUC would have
picked the worst model in run 1, since both agreed with each other and with
nothing that mattered. Run 1 had none of this and cannot say at which step it
went wrong.

Fine grain in validation uses content words from the human `dataset` captions,
not wd-tagger: 800 held-out images, ~119 words after banding and a stopword
list, ~692 pairs. Fewer pairs, trustworthy labels.

**A `--limit` run writes to `emb_pixel-smoke`** (`finetune.outdir`). One did
not, and merged 50 smoke steps over the 4,061-step model — with no copy,
because checkpointing was the feature being smoke-tested.

**Local VLMs already on this machine.** `qwen-daily`
(Qwen3.6-35B-A3B-UD-Q5_K_M) and `qwen-heavy` (Qwen3.8-27B-UD-Q4_K_M) both load
an `--mmproj`, so the endpoint `attrs` already calls is multimodal. It was
tested first for that reason and lost on both axes (§2). `qwen3-vl`
(Qwen3-VL-8B-Instruct, Q8_0 + F16 mmproj, ~10GB in
`/home/juli/models/Qwen3-VL-8B-Instruct`) is the one that won, and is now a
third entry in `/home/juli/Projects/locag/config/llama-swap.yaml` — with
`-ngl 99 -c 8192 --cache-ram 0`, which is § 14f and worth 2.35x; it ran on
auto-fit for its first two weeks and that left a third of the layers on the
CPU. Restart that service with `systemctl --user restart llama-swap.service`,
never `pkill`.
`hf download <repo> <fileA> <fileB>` fetches only the last filename — one file
per invocation, and the skipped one fails silently.

Public VLM leaderboards do not settle this: MMMU is college-level reasoning
over charts, and nothing public covers low-resolution pixel art. The blind
protocol in §2 is the benchmark, and the scores there are what a challenger has
to beat.

**Growing the hand-labelled set (§ 2c).** The sample is deterministic, so
extending it is a matter of taking more per source:

```sql
SELECT id, COALESCE(clean_path,path), source FROM images
 WHERE source=? AND clean_path IS NOT NULL
 ORDER BY (id * 2654435761) % 1000003 LIMIT ?
```

Upscale nearest-neighbour into 128px cells on mid-grey, montage 25 per sheet
with the index drawn under each cell, label subject-only, and write the labels
as `captions.model='gt-opus'`. Labelling from the montage rather than one image
at a time is what makes it affordable — 560 images is 23 sheets — and the cell
size is the honest limit: 40% of `hf:opengameart` is unlabelable at 128px, and
some of that would be readable at 512px. Images with no determinable subject
get no row, so the abstention rate is recoverable by comparing against the
sample query.

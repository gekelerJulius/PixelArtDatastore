# § 6. Running experiments


**Detach every long job** with `./gpu-job.sh <name> <cmd>` — a plain background
child dies with the session's process group and `nohup` does not help. See
CLAUDE.md.

**Validate in-loop, checkpoint, early-stop.** Every `finetune` run scores
held-out caption AUC and single-word AUC every `--eval-min` (30) minutes of
train time and at the end, overwrites `last.pt` (the adapter, 32MB not the
2.2GB merge, with the optimiser state `--resume` picks up) and `best.pt`
when the eval improves, early-stops on patience and merges the best one - for
`train`, *by fine grain* - selection on loss or on caption AUC would have
picked the worst model in run 1, since both agreed with each other and with
nothing that mattered. Run 1 had none of this and cannot say at which step it
went wrong. The text run's pairs come from `trainpairs.npz`, which goes
stale as the corpus moves: `train` refuses one that names a retired image,
and rebuilding it is `pad finetune --build`, ~80 min of card (§ 14jl,
TODO entry 152).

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
`/home/juli/llm/models/Qwen3-VL-8B-Instruct`) is the one that won, and is now a
third entry in `/home/juli/llm/llama-swap.yaml` — with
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

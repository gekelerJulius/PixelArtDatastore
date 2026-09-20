# § 14dv. No single frame represents an animation, and GIF is 48% of our bytes (2026-09-17)


`GIF` is **211,643 live images and 478.8 GB** — 5.6% of the corpus by row and
**48% of it by byte**, at 2.26 MB per file against 0.12 MB for a PNG. Every
stage in this repo opens a path with `Image.open` and never seeks, so all of it
— `features.extract`, `clean.restore`, `variants.signature`, `groups.cells`,
`embed._open`, `caption.prepare` — reads **frame 0 and nothing else**.

Sampled 600 GIFs (`probes/gif_frames.py`): **97.5% are animated**, median 14
frames, mean 54.4, p90 137, max 1478. That is roughly **11.2M frames** the
corpus has paid for on disk and never looked at. Frame 0 is at least a whole
picture — Pillow composites onto the canvas, so 0.0% are empty and 0.2%
half-drawn; the blank-intro pathology does not exist here.

It is not a *representative* picture, which is the question that matters.
SigLIP2 cosine from frame 0 to five other frames, evenly spaced, 200 animated
GIFs (`probes/gif_frame0.py`), against the scale this repo already calibrated —
`dupes.VETO` 0.99 is where a pair is a recolour of one drawing, and two images
drawn at random from this corpus sit at p50 **0.6208**, p90 0.7438, p99 0.8473:

| | p10 | p50 | p90 |
|---|---|---|---|
| mean cos to frame 0 | 0.8053 | 0.9690 | 0.9974 |
| **worst frame** | **0.7123** | 0.9457 | 0.9952 |

**53% of animated GIFs have a frame below 0.95 from frame 0, 34.5% below 0.90,
and 21% below 0.80** — below the 95th percentile of two *unrelated* corpus
images. For a fifth of them, at least one frame is about as unlike what we
indexed as a randomly chosen other drawing.

**The kill-gate says a better single frame is not the fix.** Re-picking each
GIF's representative as the medoid frame — the one closest to all the others —
is worth **+0.0172** mean cosine (0.9317 -> 0.9488), and frame 0 is already the
medoid 20.5% of the time. That is 5.5% of the 0.31 gap between frame 0 and a
random image, against the ±0.005 band the llama.cpp swap was cleared in
(throughput.md § 14s): real, and not what a 1.7M-image pass (k=6 over every
GIF, 7.6 h of card at 61.5 img/s) is for. Even the medoid sits at 0.9488, so it
misses the 0.71 frames exactly as frame 0 does. **The spread is the finding, not
the offset.** An animation is several pictures and no one of them is it.

Nothing in the store knows which images these are. `groups.frames()` counts
frames from the container header and `cmd_group` would write an `animation`
group row, but **it has never been run: 0 animation rows** against 137,298
`copy`, 192,190 `sheet` and 58,555 `variant`. As written it cannot be: it
filters `group_id IS NULL`, and `group_id` is one slot already spent on the
copy/variant grouping for most of the corpus. There is no frame-count column.

Nothing was changed here. The measurement is the deliverable, and it reframes
the storage question § 14dt left open — those 478.8 GB do not re-encode smaller
(Pillow's lossless animated WebP was 0.999x on a 144 MB sample, and `gif2webp`
is not installed), but they are not dead weight either: they are 11.2M frames
already bought and not yet indexed.

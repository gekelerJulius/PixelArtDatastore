# § 4e. `notpix` measured against real negatives: the ranking is fine, the cutoff is not (2026-09-02)


§ 4d's 0.6519 is not a measurement of how well `notpix` works. Its negatives are
the `gt-opus` subjects whose text matches a photo/screenshot/render/ui word — 40
rows out of 873, reading `gameboy screenshot`, `tileset screenshot`, `character
preview ui`, `ui bar`. **Those are pixel art.** § 4d's tower comparison still
stands (the same wrong labels applied to both towers still rank them), but the
absolute number says nothing about the stage.

**So negatives were scraped, three subreddits, one per class that actually
contaminates a pixel-art corpus:** `reddit:itookapicture` (photograph, 120),
`reddit:DigitalArt` (smooth digital painting, 120 — the hard class, because it
is art), `reddit:blender` (3D render, 111). Plus `reddit:gamedevscreens`, which
was already in the store. `pad scrape reddit --sub <x> --limit 120`, no new code.

**The positives must come from the same pipe.** Scored against the clean
dataset slices (pixelgpt, lpc, knownworld) every method returns AUC ~1.0000,
including `pixel_scale` + `n_colors` with no embedding at all. That is not
pixel-art-ness, it is pristine 16x16 PNG versus large reddit JPEG. Against
`reddit:PixelArt` — same subreddit pipe, same clean path, at the cost of a few
percent label noise because r/PixelArt is itself contaminated:

| negative class | zero-shot `notpix` | probe on `emb_image`, 5-fold | `pixel_scale`+`n_colors` |
|---|---|---|---|
| photograph | 0.9485 | 0.9998 | 0.9657 |
| digital painting | 0.9195 | 0.9711 | 0.9195 |
| 3D render | 0.9198 | 0.9943 | 0.9184 |
| game screenshot | 0.9480 | 0.9750 | 0.8828 |

**The prompt list stays.** 5-fold cross-validation flatters the probe, because
each negative class is one subreddit and it can learn the subreddit. Holding a
whole class out — train on three, test on the fourth, which is the real question
since the next contaminant is a class nobody scraped:

| held-out class | probe | zero-shot |
|---|---|---|
| photograph | 0.9793 | 0.9485 |
| 3D render | 0.9623 | 0.9198 |
| digital painting | **0.8585** | **0.9195** |
| game screenshot | **0.8554** | **0.9447** |

The probe loses on half the classes once the class is genuinely unseen. That is
the expected shape: `NOT_PIXEL` enumerates fifteen kinds of negative out of
language priors and stays open-set, a probe trained on three subreddits knows
three kinds. **A learned direction is the wrong upgrade here** — extending the
prompt list is the cheap one, and these sources are a yardstick, not a train set.

**What is actually wrong is `FLOOR`.** Against real negatives:

| cutoff | catches, of real negatives | flags, of r/PixelArt |
|---|---|---|
| `FLOOR` +0.049 | **0.17** | 0.0005 |
| +0.000 | 0.77 | 0.0595 (≈15,000 images) |
| −0.005 (Youden) | 0.80 | 0.0823 |
| −0.030 | 0.94 | 0.3157 (≈80,000 images) |

`FLOOR` is doing its documented job — it is the top of the certainly-pixel-art
span, a floor under any rule, never a cutoff — but the 4,621 images above it are
**17% of what is there**, not most of it. The review queue is built an order of
magnitude too high. r/PixelArt's own scores sit at p50 −0.045, p95 +0.002, so
the useful queue starts around 0.000 and is ~15k images from that source.

Nothing is retired on this, and the bar for doing so is higher than it looks:
`rejects` stores `path`, `sha256`, `source`, `reason`, `meta`, `at` — **no
`id`** — so retiring an image drops its row in `emb_image` and a reversal costs
a re-ingest and a re-embed, not a row move.

# § 3. How much of the corpus is training data (2026-09-01)


Counting pairs overstates them badly. Scored against 32 random images each, so
a text has to beat other images for *its own* image:

| source | pairs | true cos | null cos | lift | beats random | top 1 of 32 |
|---|---|---|---|---|---|---|
| `dataset` | 21,835 | 0.110 | 0.012 | 0.099 | 0.983 | 86% |
| `alt` | 16,809 | 0.124 | 0.017 | 0.107 | 0.933 | 79% |
| `artist` | 41,800 | 0.099 | 0.059 | 0.040 | 0.798 | 27% |
| `title` | 529,844 | 0.092 | 0.069 | 0.023 | 0.696 | 24% |

**A randomly-paired title scores 0.069, above `align.GATE` (0.068).** An
absolute cosine over titles filters on phrasing, not content: it admits
"Beginner pixel artist looking for an indie dev to work with" (0.145) and drops
"platinum band ring vintage antique" (0.003). The null is source-dependent,
which is why `align.py` refuses to compare its sources to each other — the same
conclusion reached from the opposite direction.

So the filter is a rank, not a cosine, and one text may supervise at most 8
images: `artist_text` above the gate is 33,890 pairs made of 1,647 distinct
strings, pack blurbs stamped across every sprite in the pack.

At rank ≥ 0.90 with that cap, held-out excluded: **194,937 pairs over 146,711
distinct texts** — title 157,532, dataset 17,469, alt 14,307, artist 3,845.
`alt` is the surprise: 16.8k pairs nothing was using, at the highest lift in the
corpus.

By corpus source the training set is **72% reddit** (PixelArt 52.3%, IndieDev
12.2%, gamedevscreens 6.7%), and `hf:opengameart` — 264,378 images, 38% of the
corpus — supplies 2.8%. Not a filter bug: those rows hold 1,089 distinct tag
strings and 1,143 distinct descriptions for 264k images, ~240 images per pack,
so the cap truncates them by design. Nothing per-image exists on them to scrape.

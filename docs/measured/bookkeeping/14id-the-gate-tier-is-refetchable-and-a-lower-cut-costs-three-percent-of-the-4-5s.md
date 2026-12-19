# § 14id The reject gate's files are re-fetchable, and a lower cut is priced per score

2026-10-11. The nvme reached **57 MB free**; pixilart's scraper had failed
25,756 writes on `OSError` by then.

## Where the disk was

Files still on disk behind retired rows, from a 2% sample per reason
(unlabelled rows):

| reason | rows | on disk | est. |
|---|---|---|---|
| `reject_gate` | 7,218,355 | 1.00 | ~990 GB (per source: pixilart 618, spriters 123, reddit-authors 124) |
| `snow` | 19,719 | 1.00 | 30 GB |
| `duplicate` | 1,520,714 | 0.09 | 19 GB |
| `blank` | 183,335 | 0.47 | 15 GB |

`reject_gate` was in no purge tier. `pad purge --tier deterministic --apply`
freed 57.8 GB (264,121 files).

## The gate tier's urls serve the row's bytes

A random sample of `reject_gate` rows, url from `seen` by sha1 of the url
(the path's stem), downloaded with `purge._download`, sha256 against the row:

| source | same bytes |
|---|---|
| pixilart | 144/150 = 0.960 [0.915, 0.985] |
| reddit-authors | 150/150 = 1.000 [0.976, 1.000] |
| spriters (archive members) | 59/60 = 0.983 [0.911, 1.000] |

Against `manual_review`'s 13.5% (§ 14hk). So `purge.GATE` is a tier, purged
to a budget in random order: `pad purge --tier gate --gb 300 --apply` took
**3,072,325 unlabelled files, 300.0 GB**; 364 GB free after. `purge.refetch`
still reads LABELLED rows only, so a gate-tier restore is not written.

## Two things found on the way

* `purge.files` unlinked any path a row named. 232k rows name files outside
  the store, and 11 of `/home/juli/Projects/TheKnownWorld/assets`' files
  ("blank", "too small", one `manual_review`; retired 2026-08-31 and
  2026-09-06, the directory untracked in its repo) are gone with no copy here.
  It now unlinks under `STORE` only (`tests/test_purge.py`).
* The deterministic tier now runs once a day on the cpu lane
  (`pipeline.loop`).

## What a lower cut costs

`probes/gate_five_v5.npz`: v5's out-of-fold p on the owner's five scores,
share of each score retired at a cut. `*` is the live cut.

| source (n of 4-5) | cut | 1 | 2 | 3 | 4-5 lost |
|---|---|---|---|---|---|
| pixilart (387) | 0.773* | 88.0% | 32.7% | 9.0% | 0.008 [0.002, 0.022] |
| | 0.70 | 92.9% | 48.0% | 15.6% | 0.028 [0.014, 0.050] |
| | 0.60 | 96.2% | 62.3% | 29.1% | 0.052 [0.032, 0.079] |
| | 0.50 | 97.8% | 71.8% | 39.7% | 0.075 [0.051, 0.106] |
| spriters (558) | 0.824* | 80.4% | 45.1% | 8.8% | 0.009 [0.003, 0.021] |
| | 0.70 | 89.8% | 62.2% | 17.0% | 0.029 [0.016, 0.046] |
| | 0.60 | 93.8% | 72.1% | 23.8% | 0.036 [0.022, 0.055] |
| reddit-authors (166) | 0.913* | 83.6% | 33.3% | 23.5% | 0.006 [0.000, 0.033] |
| | 0.70 | 97.7% | 86.1% | 52.9% | 0.024 [0.007, 0.061] |
| reddit:* (1,485) | 0.718* | 94.4% | 81.7% | 6.7% | 0.001 [0.000, 0.004] |
| | 0.40 | 96.8% | 84.9% | 10.0% | 0.003 [0.001, 0.007] |
| pixeljoint (533) | 0.718* | 93.6% | 54.5% | 1.9% | 0.006 [0.001, 0.016] |

Live gated rows a cut would retire (1% sample of stored `reject_p`):
pixilart 1.17M at 0.70, 2.68M at 0.60, 3.97M at 0.50, of 7.38M; spriters
~121k at 0.70 and ~286k at 0.60 of 1.58M; reddit-authors ~14k at 0.70 of 83k.

## Limits

* The scored rows are deck-drawn, not a draw of the corpus, so the table is a
  rate per score and says nothing of how many live rows under the cut are bad.
  No deck has read live rows under v5's cut uniformly: the 1,063 scores given
  since the freeze are 81-90% 1-2 in *every* band from p 0 up, which is the
  medium and readgate decks' selection.
* Stored `reject_p` is v4's on rows scored before 2026-09-29 and v5's after;
  the table is v5 alone.
* The recoverability sample is 60-150 per source; the other sources (2% of
  the tier's bytes) were not sampled.

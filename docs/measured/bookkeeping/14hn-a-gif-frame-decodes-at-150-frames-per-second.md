# § 14hn. A GIF frame decodes at 150 frames/s: the corpus's 19M frames are 2.9 h of CPU (2026-10-09)

TODO entry 56's unmeasured half — the entry said "time GIF extraction on 1,000
files first; the rate is unmeasured". 1,000 live rows with `n_frames > 1`
(`state = 'live'`, `md5(id::text)` order so the draw is not one artist's
upload), opened and every frame decoded one at a time (`seek` then
`convert("RGBA")`, nothing kept beyond the count), cores 8-19, no card,
read-only.

**Population now: 910,096 live animated rows, 18,964,595 frames.** § 14ea's
459,069 files is stale; the population has doubled since it was written.

**Rate: 19,550 frames in 130.3 s = 150.0 frames/s, 7.67 files/s.** Per file p50
52.5 ms, p90 300.4, max 4,542.9; per frame p50 8.47 ms, p90 12.76, max 155.5.
Peak RSS 373.2 MB with one frame in hand — holding the corpus's frames is not
on the table, and one-at-a-time costs nothing to prove.

**The corpus at that rate: 35.1 h on one core, 2.9 h on the 12 E-cores.** The
GIF half of entry 56 is a day of CPU, not a month.

**The durations are there.** 19,511 of 19,550 frames (**99.8%**) carry a
non-zero `duration`, so a sequence table can store timing as well as order.
`clean`'s montage keeps the keyframes and throws the durations away, so the
original file is the only source of them.

**The other way in is already recorded.** **672 of the 1,000 rows carry a grid**
(a keyframe montage `clean` wrote), 671 of them cut through `meta.grid`
(rows, cols, cw, ch — arithmetic, not stored boxes), 7,611 cells in 14.0 s =
**543.4 cells/s**, 1.8 ms a cell. Two thirds of the animated corpus is a sheet
with its grid recorded; the third that is not is the file-decode path.

The entry's yardstick — 100 proposed sequences a person checks, lower bound
0.80 on "a real animation, in the right order" — is owner-blocked, so the pass
is not booked. The rate is what the entry asked to be measured first, and it
clears the entry's own bar for being cheap.

Script: `probes/gif_frames.py` (read-only, no writes).

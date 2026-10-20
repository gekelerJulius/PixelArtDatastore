## 56. Animation sequences: ordered frames out of sheets and GIFs

* **Status quo** - nothing records an animation as an ordered sequence.
  `groups.split` wrote 1,428,930 cells with `meta.cell = [row, col]`, dropping
  any cell whose bytes repeated an earlier one - so a ping-pong idle lost its
  return frames and any held frame. Entry 74 stopped the cutting and entry 75
  retires those cells, which **helps this entry rather than hurting it**: the
  order and the repeats are read off the whole sheet and its recorded grid,
  where a cell row could only ever lose them. Nothing marks which rows are
  animations and which are tilesets. The 459,069 live animated files are one
  image each (18,977,937 frames, § 14ea); entry 66's montage indexes them but
  stores no durations. This entry is the generative-sequence half only.
* **Improvement** - training data for downstream animation generation, if it
  is ever wanted. A deterministic proposal:
  - a sheet row is a sequence when its cells share one size and consecutive
    cells differ by a small, non-zero share of pixels;
  - its frame order and repeats are read back from the parent sheet, which is
    kept;
  - a GIF with `n_frames > 1` gives its frames and durations directly.
  Yardstick: a person checks 100 proposed sequences, and the lower bound of
  "a real animation, in the right order" is at least 0.80 before a corpus
  pass is priced. Entry 39's frame/different verdicts are free negatives.
* **Code ready** - partial: `groups.frames`, the cell grid, and the kept
  parent sheet. The sequence table (entry 73's relation shape), the row
  detector and the GIF frame extraction are not written.
* **Time** - ~2 days of work, CPU only. Time GIF extraction on 1,000 files
  first; the rate is unmeasured.

**2026-10-19** - no longer only "if it is ever wanted": the frames are the
character half of the generator's reference pairs (entry 155), since no
`animation` group kind exists and asset packs have almost no source left.
567,938 live animated files. The GIF half (frames and durations, 2.9 h of
E-cores, § 14hn) is what 155 needs first; the sheet-row detector can follow.

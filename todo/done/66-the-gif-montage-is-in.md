## 66. The GIF montage is in `clean`; the pass is running

* **Status quo** - built and running (2026-09-20). `clean.keyframes` /
  `clean.montage` live inside `restore()`: `MIN_CHANGE = 0.01` against the last
  kept frame, floor 4 keyframes, **cap 25 cells** (the owner, down from the
  probe's 32), even spacing with first and last always in, `MAX_READ = 400` and
  a `features.MAX_PIXELS` budget for the `RLIMIT_AS` workers. `run()` writes
  `sheet` and `meta.grid` with it so `split` never re-examines a montage, and
  the existing `rewrote` branch drops the vector, stats, align rows, hashes and
  dupe cosines. Measured over 120 random live GIFs through the real
  `restore()`: 79.2% become a montage, 13.9 cells each, 29.5% capped, 0 errors,
  1.80 s/GIF on one core (§ 14ea).
* **Improvement** - what is left is the gate, unchanged: a person reads 100
  captions written from a montage against the same 100 from frame 0 and prefers
  the montage on a 0.80 lower bound. The **embedding** half stays open and is
  not priced here: a better single frame is ruled out (the medoid is +0.0172
  mean cos against a +-0.005 band, § 14dv), and k vectors per GIF breaks the
  one-row-one-vector assumption `dupes`, `outliers.isolation` and `suspects`
  are built on. Supersedes the indexing half of entry 56, which stays for the
  generative-sequence half.
* **Code ready** - yes, except the 100-card deck.
* **Time** - ~19 h across the CPU pool for the re-clean, ~2 h of card to
  re-embed.

**Done 2026-09-25.** The re-clean ran: 471,835 of 493,078 live multi-frame
files carry a derived montage (7,229 still pend `clean`). The gate was taken
by entry 95 instead (§ 14ev): on the heads the montage is never worse than
its frames and beats one random frame on the reject gate, and the owner
declined the 300-card caption A/B that would have been this entry's deck.

# 97. Snow retires art under grain and drawings on static

* **Status quo** - `pad/snow.py` retires an image when >= 60% of its opaque
  16px tiles are random noise. In the backfill's 3,179 live flags, about 130
  were read and 7 of them were real images. Three are grain or dither
  illustrations (487193, 541118, 8384957). Four are figures drawn on static
  (11371540, 11371623, 13238628, 12365137). The canvases start at 0.60, below
  the art, so no cut separates them (§ 14et). `pad snow --apply` is held. The
  live rule still retires arrivals: 252 `snow:` rejects on 2026-09-24.
* **Improvement** - spare an image whose non-noise tiles form one large
  connected region inside the frame, such as a figure or a painted subject.
  Keep retiring the canvases, where the non-noise tiles are a text strip or
  scattered dots. `scipy.ndimage.label` over the tile mask is enough.
  Yardstick: every one of the 7 is spared, and at most 1% of a fresh
  200-card read of what is still flagged is art (per
  retire-membership-over-count). The first rule's canvas hits drop by less
  than 10%.
  Then: re-score every `snow:` reject with the new rule and `pad restore` the
  ones it spares, run `pad snow --apply`, and update § 14et.
* **Code ready** - yes. `snow.spared` is live, and `pad snow --rescore`
  restored 422 rejects (§ 14fm).
* **Time** - the 200-card read, then minutes of CPU. No card.

**2026-09-29** - the rule, the rescore and the restore are done. All 7 are
spared, and 3.5% of the other flags are, well under 10% (§ 14fm). Left: read
the 200 `snow:still` cards on `/label?q=readgate`. At <= 1 art, run `pad snow
--apply` (75 live rows). Two or more art cards means the rule needs another
look first.

**2026-09-29, read** - 195 scored 1, 5 scored 2-3, and **0 scored 4-5** (ub
1.8%) (§ 14fm, `snow_spare.py --read`). Against "<= 1 art" it fails. Against
the owner's five-score rule for retiring rules it passes. The four live ones
among the five were already restored by their answers. Sparing a compact
region (both sides >= 3 tiles) would catch them, but it would also spare 15%
of the 1s, over the 10% bar, so it is not adopted. **Owner's call**: `pad snow
--apply` (75 live rows) under the five-score reading, or another look at the
rule.

**2026-09-29, done** - the owner took the five-score reading: losing the few
art pieces the rule still catches is the price of retiring the trash. `pad snow
--apply` retired 79 live rows (75 at the read, plus 4 arrivals since). The
rule stays as it is. `pad restore` reverses any of them.

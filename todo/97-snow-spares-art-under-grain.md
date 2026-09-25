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
* **Code ready** - no. The tile mask exists inside `snow.of`. The contact
  sheet script is `scratchpad/sheet.py`, and the rescore is shaped like
  `scratchpad/rescore.py`.
* **Time** - ~2h CPU plus a 200-card read. No card.

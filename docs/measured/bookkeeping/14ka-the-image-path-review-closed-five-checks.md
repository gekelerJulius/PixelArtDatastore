# § 14ka. The image-path review: five suspicions closed on the store, two fixes shipped (2026-10-22)

A stage-by-stage read of what happens to an image from ingest to caption
turned up seven things that looked wrong. Each was asked of the store before
anything was booked. Five closed with a number; the two that did not are the
caption input (§ 14kb) and the shifted JPEG grid (§ 14jz).

**The medium band is filling with arrivals.** Live rows with no human medium
label in the gate's 0.05-0.5 band (`probes/image_path_review.py`): 89,372
added before the gate fired on 2026-09-22 (3.8% of that cohort), 311,218
since (8.8%). `medium.gate_loss` on the 3,342 answered `:gate` cards puts the
pixel art lost under a retire at 0.5 at 19,539 of 3,991,192, **0.49% against
`LOSS` 5%** - but every one of those cards was dealt before most of the
arrivals existed, so the bound is about the old band. 200 fresh cards (154
arrivals) were dealt into `gate` at priority 210, top of `/label`; entry 76's
re-run reads them.

**Closed:**

| suspicion | measured | verdict |
|---|---|---|
| `variants.signature` reads the junk RGB under alpha=0, so a copy with a different clear canvas is never proved | zeroing it before signing proves 1 of 6,000 live suspected pairs (shape_sha differing) a copy or recolour, upper bound ~0.09% (`probes/dupes_alpha_sig.py`) | not worth a re-sign |
| `outliers.measure`'s `edge_density` and `noise` read that same RGB, and both feed reject v5 | zeroing it changes either input on 56 of 1,500 live transparent rows (0.037), median \|dp\| 0.0000, p95 0.0000, max 0.0446; **0 cross their source's cut, [0, 0.0025]** (`probes/reject_alpha.py`, both arms measured fresh) | left as is; the comment in `outliers.py` says why |
| reject v5's `age_d` is anchored at 2026-09-01, so posts after it read as young and drift | pixilart over the last 45 days by post age: after the anchor mean p 0.606, 57.7% retired, against 0.538-0.683 across the older bands, no trend (`image_path_review.py`) | no drift to fix |
| `caption-qwen3-vl` stores an empty text on a failed request, which then counts as done | 0 empty of 2,103,424 stored (same script) | the `soft=True` path already leaves a failure pending |
| a lossy WebP with alpha gets its alpha binarised by `restore`'s palette rebuild | 19 files of 20,312 live WebP with alpha are VP8 (16 with semi-transparency); a one-off count, not kept | too few to matter |

**Shipped the same day:** what qwen3-vl is sent (on black, bicubic to 768;
§ 14kb measures it) and a phase-aware fallback in `clean._detect` (§ 14jz).

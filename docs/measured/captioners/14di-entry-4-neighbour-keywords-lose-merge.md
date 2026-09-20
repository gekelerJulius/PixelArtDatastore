# § 14di. Entry 4: neighbour keywords lose to the merge wherever the quorum lets them speak (2026-09-15)


`probes/neighbours_gate.py`, the stage's own path in memory - `neighbors.topk`
(k=16, CPU) -> `texts` -> `keywords`, one text-only qwen3-vl call - on the 648
hand-written `opus` subjects; nothing written. 549 (0.85) have
>= `QUORUM` neighbour texts and reach the call; 457 come back with keywords.
584 calls/min at 94% of the card and 190W, 0 errors.

| where | n | keywords on | neighbours | qwen3-vl | florence2 | merged | neighbours - merged |
|---|---|---|---|---|---|---|---|
| all | 648 | 457 (0.71) | 0.416 | 0.453 | 0.357 | 0.580 | **-0.164 [-0.217, -0.114]** |
| at or above `align.GATE` | 647 | 456 | 0.414 | 0.452 | 0.355 | 0.579 | -0.164 [-0.217, -0.112] |
| below `GATE` (fires today) | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | - |

subj@12 on the images that got keywords. **Promoting the source everywhere** -
keywords where the quorum agrees, `merged` elsewhere - is **-0.116
[-0.154, -0.079]** against `merged` alone.

* **As a primary source it is ruled out**: the whole interval sits below zero,
  and even qwen3-vl alone out-names it (0.453 against 0.416), so § 2g's 44.9%
  material is not reaching the extraction.
* **Where it fires today the probe is blind**: 1 of 648 `opus` subjects is
  below `GATE`, because the hand-written set was drawn from images the other
  sources describe. The last-resort role is neither confirmed nor refuted here;
  it stays as it is.
* **Cost** had it been promoted: 0.85 of images reach the call, 16.7h
  corpus-wide at this rate.

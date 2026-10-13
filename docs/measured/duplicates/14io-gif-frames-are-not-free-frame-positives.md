# § 14io. A GIF's own frames are not free `frame` positives: the VLM calls 0.587 of them "same" against 0.909 of the hand pairs (2026-10-13)

TODO entry 125's yardstick for entry 39. Entry 39 is short ~96 `/pairs`
verdicts, and every animated row holds frames of one drawing by construction,
so `probes/frame_free.py` cut cell 0 and one differing cell k out of the
montage `clean` wrote for each of 300 gated live animated rows (a 2% id slice,
7,993 in the pool, one pair an image) and sent them through
`frame_gate.ask` - same request, same prompt, same `caption.prepare`.

**The bar, written before the run:** recall on the free pairs within +-0.05 of
the 22 hand frames (TOST), else the free half is a different population and
is dropped. The docstring also says what that bar could not do: 20 of 22 has
a 90% half-width of ~0.10 on its own, so no free sample could have *passed*
it. It did not need to.

| | said same | mean P(same) | AUC against the 32 hand `different` |
|---|---|---|---|
| hand frames (22) | 20 = 0.909 [0.708, 0.989] | 0.863 | 0.670 [0.520, 0.820] |
| free frames (300) | 176 = 0.587 [0.529, 0.643] | 0.580 | **0.475 [0.385, 0.564]** |
| free - hand | **-0.322** [-0.437, -0.179] | -0.283 [-0.397, -0.147] | |

(95% bootstrap over pairs, seed 0; the 90% interval the TOST reads is
[-0.423, -0.202].) The difference excludes zero by 3.6 times the +-0.05 bound,
so this is the population and not the 22 labels: **the free half is dropped**,
and entry 39 still needs a person's verdicts.

**What it says about the instrument, which is the part worth keeping.** These
pairs are frames by proof, and qwen3-vl answers "different" to 41% of them -
the same rate it gives pairs a person called different (P(same) 0.580 against
0.627, AUC 0.475, chance inside the interval). The recall does not move with
the animation's length (90/150 at 4-8 keyframes, 86/150 at 9+). So § 14cg's
0.909 was measured on the easy end of "frame": `/pairs` deals near-duplicate
neighbours at cos ~0.99, while 53% of GIFs hold a frame under 0.95 from
frame 0 (§ 14dv). The gate question "can a VLM tell a frame from a different
sprite" is answered yes only for frames that already look alike.

Not measured: which of the 124 misses are slideshows or scene cuts rather
than one moving drawing (nobody looked at them), and the card's utilisation
(300 requests, under a minute). The answers are in `probes/frame_free.json`.

The sheet-cells half of entry 125 (cells as one object each, for 118) is not
run: 118 stopped asking for labels when five fine-tunes sat at 77-81.

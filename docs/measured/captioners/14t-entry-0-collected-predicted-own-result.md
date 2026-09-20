# § 14t. Entry 0 is collected, and it predicted its own result (2026-09-05)


All five slices entry 0 named are recaptioned with `qwen3-vl`, at 100%
coverage: `reddit:IndieDev` 42,106, `reddit:gamedevscreens` 22,330, `freepixel`
14,707, `itch` 6,235, `searx:pixel art` 906. Yardstick as the entry specified
it - `pad bench caption qwen3-vl,florence2 --set opus -n 1000 --by-source`, run
on the E-cores (`taskset -c 8-19 PAD_DEVICE=cpu`) against a live pipeline, so
it cost no card at all:

| slice | n | qwen3-vl | florence2 | delta | entry 0 predicted |
|---|---|---|---|---|---|
| `reddit:gamedevscreens` | 51 | 0.340 | 0.180 | **+0.160** | +0.160 |
| `reddit:IndieDev` | 78 | 0.380 | 0.225 | **+0.155** | +0.155 |
| `searx:pixel art` | 53 | 0.359 | 0.205 | **+0.154** | +0.154 |
| `freepixel` | 80 | 0.468 | 0.342 | **+0.126** | +0.126 |
| `itch` | 78 | 0.314 | 0.229 | **+0.085** | +0.085 |

The four slices where qwen3-vl loses were correctly left on florence2 and still
lose by the same margins (`searx:things` 0.691 against 0.745,
`reddit:PixelArtNSFW` 0.321/0.358, `reddit:AnimatedPixelArt` 0.309/0.327,
`pixelgpt` 0.244/0.256), and `hf:opengameart` is still hopeless on both
(0.095/0.048). So the per-slice table entry 0 was ordered by was not a
post-hoc rationalisation of a pass that had already run: the same numbers came
back off the finished corpus.

**What this changes is the schedule, not the score.** Entry 0 was the only
thing queued ahead of entry 22 for the card, and the reason it outranked it was
its size. It is spent, so entry 22 - one encoder for `emb_image` - is now the
top of the card queue, and it unblocks entry 26 and shares its
pipeline-stopped window with entry 23's schema change. (§ 14u then killed
entry 23 before that schema change was made, so entry 22 has the window to
itself.)

**The trap in reading this table** is the `cov` column, which is why
`--by-source` prints it. It reads stored captions only, so a slice that was
never recaptioned shows the *old* model's score at coverage 1.00 and looks like
a fair comparison. The five rows above are trustworthy because their coverage
went 0 -> 1.00 across this pass; `reddit:AnimatedPixelArt` and
`reddit:PixelArtNSFW` sit at 0.98 on the qwen3-vl arm from incidental captions
and are quoted here only to confirm a sign, not a magnitude.

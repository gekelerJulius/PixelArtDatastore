# § 2f. "The artist is right" is false on average, and align knows which ones (2026-09-02)


`attrs` ranks the artist's own words above all four models unconditionally, on
the grounds that a human who made the picture knows what it is. On the
hand-labelled subjects that is not what happens:

| source, on the 658 labelled rows that carry artist words | names the subject |
|---|---|
| qwen3-vl | 0.368 |
| florence2 | 0.302 |
| **the artist** | **0.233** |

The artist is the *worst* of the three overall. What rescues the rule is that
`align` already scores those words against the image, on all 67,907 rows that
have any, and the score separates them:

| `align.cos`, source `artist` | n | artist names the subject |
|---|---|---|
| below 0.068 (`GATE`) | 15 | 0.133 |
| 0.068 – 0.10 | 38 | 0.132 |
| 0.10 – 0.15 | 70 | 0.357 |
| ≥ 0.15 | 17 | 0.471 |

At or above 0.10 the artist is right 0.379 [0.276, 0.483]; below it, 0.132
[0.057, 0.226]. The difference is **+0.247, CI [+0.107, +0.377]**.

**The break is at 0.10, not at `GATE`.** 0.068 was calibrated for a different
question (content overlap against a null) and does not separate this one at all
— 0.132 against 0.133 across it. `attrs.ARTIST_GATE` is therefore its own
constant, and above 0.15 the artist beats every model, which is the half of the
original rule that was right.

Demotion, not removal: the artist keeps its slot in the prompt and loses its
priority. A 64-token text tower cannot tell a terse-but-correct title from a
misleading one, and *Candle in the Clouds* fails in both directions.

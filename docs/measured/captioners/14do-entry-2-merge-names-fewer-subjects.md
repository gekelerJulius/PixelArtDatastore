# § 14do. Entry 2: the merge names fewer subjects from `<CAPTION>`, -0.026 [-0.046, -0.008]; the detailed token stays (2026-09-15)


`probes/florence_merge.py`: the 648 `opus` subjects with a florence2 row, the
shipped `attrs.PROMPT` built blind, then the same prompt with its one
`[florence2]` caption swapped for a fresh `<CAPTION>` (86 -> 11 words), every
other source untouched; `attrs_arms.arm`, paired by image.

| arm | subj@12 | vs base | merged words | calls/min | card | prompt tok/call |
|---|---|---|---|---|---|---|
| base (today) | 0.551 | - | 46 | 141.3 | 95% 194W | 495 |
| `<CAPTION>` into the merge | 0.525 | **-0.026 [-0.046, -0.008]** | 44 | 157.0 | 94% 194W | 405 |

base reproduces § 14dj's order arm (0.552, 141.3 calls/min, 502 tokens), so it
is today's stage.

* **The short caption loses in the merge** although it tied on its own (§ 14dk,
  +-0.037): the 75 words it drops carry subject evidence the merge uses, and the
  interval excludes zero.
* The shorter prompt makes the merge 1.11x faster and Florence is 1.6x; neither
  buys back a subject, and on existing rows a switch is still 11.7h of re-caption.
* Entry 2 closes: `<MORE_DETAILED_CAPTION>` stays.

## 30. The attribute answer key, and the instruments to score against it

* **Status quo** — `facets.py` sorts every attribute by who can answer it:
  MEASURED (arithmetic), SEEN (`viewpoint`, `outline`, `dither`, `edges`, a
  person in `/label`), SAID (the caption). 2,621 answers.
* **Improvement** — per SEEN attribute, the cheapest instrument that clears
  **precision at a coverage against the 0.86 inter-annotator bar** (§ 14af),
  never accuracy at full coverage.
* **Code ready** — yes: the one-deck draw (§ 14av), `pad probe` →
  `image_facts`, `image_stats.dither`, `image_stats.aa`, `tests/test_facets.py`.
* **Time** — a person; no card.

| attribute | state |
|---|---|
| `outline` | **settled**: 0.791 [0.719, 0.852] against a 0.544 majority, shipped on 622,421 rows (§ 14aj) |
| `viewpoint` | **resolved and weak**: clears its baseline by 0.021 and what it learned is flat-vs-not (§ 14ak) |
| `dither` | **an instrument**: `image_stats.dither` 0.761 [0.668, 0.844] over 8,122 rows at >= 0.056; the deck is exhausted (§ 14at) |
| `edges` | **provenance, not a probe**: 0.440 against a 0.568 within-source majority inside r/PixelArt (§ 14bn). Ships as source rules: `hf:lpc-4view` soft shading (lb 0.93, § 14bm), `hf:opengameart` not hard pixels (lb 0.90), `pixelgpt` hard pixels (lb 0.72), and `aa <= 0.0033` as not anti-aliased |

**Next, in order.** (1) ~150 more `edges` cards inside `reddit:PixelArt` only;
yardstick three-class accuracy there beating 0.568 with its lower bound, re-read
by `probes/edges_v3.py`. If it stays at 0.44, `edges` is a group column and this
entry closes on the four rules. (2) The tag axis as a table (entry 73's
`attr='tag'`): 32 tags separate `viewpoint` at p<0.01 and the 47 `source` tags
score `edges` at 0.673. (3) One more non-top-first label in `dither`'s
0.18-0.32 bin. (4) Further `outline` labels are worth most in
`hf:opengameart`, `hf:lpc-4view` and `reddit:PixelArt`.

**2026-09-27** - the SEEN four are 177-810 answers each and blind at ±.02-.07
on every head (§ 14ey); entry 99 serves them uniformly with targets from their
learning curves, entry 100 re-asks them, and entry 104 adds the outline
detector as a MEASURED instrument to score against this key.

**2026-09-27 — scheduled.** § 14ez's curves still climb for all four. The
default deck serves them first as `attrs:<attr>`, the attrs draw focused on
one attribute, with these targets:

| attribute | target |
|---|---|
| viewpoint | 2,439 |
| outline | 1,501 |
| edges | 1,956 |
| dither | 1,934 |

The draw is stratified, not uniform. That suits the heads; a corpus prior
would need its own uniform deck.

**2026-10-04 - low priority (owner).** Kept, but its cards come after the
more important decks. Human answers today: dither 1,066 / 1,934, edges 568 /
1,956, outline 220 / 1,501, viewpoint 321 / 2,439; `edges` in
`reddit:PixelArt` holds 256 of the ~400 that step (1) wants.

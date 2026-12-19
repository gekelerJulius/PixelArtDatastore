# § 14hc. A colour is cut out with its phrase: artefacts 42% -> 3% of rep merges, content within ±0.03 of the word filter, and an LLM rewrite is not the better target (2026-10-04)

§ 14hb's arm 3s strips colour word by word, so the family text reads "wearing
a outfit with and accents and footwear". `variants.uncoloured` now cuts a
colour together with what was built around it:

* a shade modifier with its colour ("light blue"), plurals ("greens"), lists
  ("red, white and gold") and compounds ("blue-haired");
* a phrase that only carried colour ("in shades of X", "with X and Y accents",
  "a palette dominated by ...");
* then the residue: the article agrees with the word now after it, and a
  dangling "and"/"with"/comma goes.

A shade word on its own ("a dark background") stays, as the scored filter
keeps it.

The target was idea 3: qwen3-vl rewrote each rep merge with every colour
removed and was told to change nothing else. That is one text call per
family, 436 calls in 226 s (116/min, with the pipeline briefly up beside it).
Same 485 members in 436 families and the same ruler as § 14hb. Script:
`probes/recolour_caption.py target`, then `phrase`.

```
436 rep merges                     word filter   phrase (built)   LLM rewrite
colour words left                  0.000         0.000            0.273
artefacts (ARTEFACT regex)         185 (42%)     13 (3.0%)        76 (17%)
GPT-2 nll/token                    3.914         3.842            3.823
  phrase - word                    -0.072 [-0.085, -0.059]
  llm - phrase                     -0.019 [-0.032, -0.005]
chrF to the LLM                    96.6          95.0  (-1.59 [-1.94, -1.24])
pixel_nouns cos to the LLM         0.9251        0.9193 (-0.0058 [-0.0097, -0.0020])

R@1 of the member                  siglip2                  pixel_nouns
A own merge                        0.223                    0.313
C word / phrase / llm              0.202 / 0.204 / 0.188    0.243 / 0.249 / 0.252
3s word (§ 14hb)                   0.237                    0.318
3s phrase (built)                  0.227                    0.307
3s llm                             0.235                    0.315
3s phrase - 3s word                -0.010 [-0.027, +0.004]  -0.010 [-0.032, +0.012]
3s llm - 3s phrase                 +0.008 [-0.010, +0.027]  +0.008 [-0.015, +0.031]
3s phrase - A                      +0.004 [-0.039, +0.046]  -0.006 [-0.049, +0.038]
```

Readings:

* **The grammar is fixed.** 42% of rep merges read broken after the word
  filter and 3.0% [1.6%, 5.0%] after the phrase cut. A judge that is not our
  regex agrees: GPT-2 finds the phrase text more probable by 0.072 nats per
  token, with a bound of ±0.013. The 13 that remain are mostly colour used as
  a predicate ("the body is blue, with ..." -> "the body is, with ...").
  Fixing those needs a parse, and spaCy's `en_core_web_sm` is already
  installed if that is ever worth doing.
* **Content holds.** The phrase cut against the word filter is -0.010
  [-0.032, +0.012] on `pixel_nouns`. That bound is ±0.022 around the estimate,
  under a third of the 0.070 gap that 3s closes, and the arm still ties A
  (-0.006 [-0.049, +0.038]). It deletes words that carried only colour, so the
  text towers lose nothing they used.
* **The LLM is not a better target.** Told to remove every colour and change
  nothing else, it kept one in 27.3% (mostly "black background" and "-ish"
  shades), and it left its own holes in 17% ("with a and color scheme",
  "featuring and hues"). Its edge on GPT-2 (-0.019) is mostly the colour words
  it kept, which are fluent English. It does not win on content either:
  +0.008 [-0.015, +0.031] over the phrase cut. So chrF and cosine *to* it are
  not quality: the phrase cut is further from the LLM than the word filter
  (-1.59 chrF) because it also drops the colour-meta phrases the LLM kept
  ("in warm tones", "with a cool palette").

By eye, on 6 families read whole and 39 more by their word diffs: where the LLM and
the phrase cut differ, the LLM kept a colour or a colour phrase in nearly
every case. In 12 of 436 it dropped content words that the phrase cut keeps.
Where they agree, as they do word for word in 151 of 436 (34.6% here, against
27.5% for the word filter), the text reads as written.

Adopted: `variants.uncoloured` is the phrase cut, and `variants.captions`
reads through it. Nothing is stored, so nothing is re-run. The LLM pass is
not worth its card (one call per family, 140,893 families, ~20h at 116/min).

# § 14hd. A spaCy parse is no better than the phrase cut, and the cut's real hole was its vocabulary: "blonde" left a hue in 10.8% of rep merges (2026-10-04)

§ 14hc's cut left three kinds of residue: a predicate ("the body is, with"),
a participle ("rendered."), and an emptied carrier noun ("dominated by.").
Two challengers were built against it:

* **v2**, the same regex with more rules.
  * A copula whose colour was the whole predicate goes with it.
  * A colouring participle goes with its phrase.
  * A carrier phrase goes only where a colour was cut, so "using a limited
    palette" stays.
  * Quoted text is left alone: 'RED ROCKET' had become ' ROCKET'.
  * The noun list adds "color scheme" (before "color", or "scheme" was
    left), "hints of", "touches" and "flecks".
  * The shade list adds lighter, darker, deeper and brighter.
  * The vocabulary adds 20 hue words the 27 basic terms miss.
* **spacy**: `en_core_web_sm`'s dependency tree. It drops a colour, then
  whatever existed only to carry it: an emptied carrier noun, its
  preposition, a copula with no predicate left, and a colouring participle.

§ 14hc's yardsticks were partly its own. Its "0 colour words left" counted
leaks with the stripper's 27 words, and its artefact regex is what the rules
were written against. Here:

* **Held-out text.** 1,000 rep merges of variant families outside § 14hb's
  sample (`probes/recolour_caption_heldout.json`). The last v2 rules were
  written after reading 25 of them. The 25 quoted below are the next 25,
  read only after the rules were fixed.
* **Two fluency judges.** GPT-2 NLL per token, and the mean P(acceptable)
  per sentence under a CoLA classifier (`textattack/roberta-base-CoLA`).
* **Leak count.** Hue words outside the 27 basic terms (`HUES`), counted
  separately from ambiguous ones such as "rose" and "lime".
* **Content lost.** Non-colour content words a cut removed, per caption.
* **Content ruler.** § 14hb's arm 3s, on the same 485 members.

Script: `probes/recolour_caption.py improve`.

```
held-out, 1000      hue left  RESIDUE  content lost  GPT-2   CoLA
orig                0.108     0.000    -             3.533   0.859
word filter         0.000     0.007    0.00          3.829   0.812
v1 (§ 14hc)         0.108     0.014    0.03          3.798   0.822
v2 (adopted)        0.000     0.001    0.03          3.795   0.825
spacy               0.000     0.003    0.19          3.799   0.825
  v2 - v1           GPT-2 -0.003 [-0.006, -0.001]  CoLA +0.0034 [+0.0009, +0.0063]  16% of texts differ
  spacy - v2        GPT-2 +0.004 [+0.000, +0.008]  CoLA -0.0003 [-0.0031, +0.0024]  11% differ
  v1 - word         GPT-2 -0.031 [-0.036, -0.025]  CoLA +0.0094 [+0.0045, +0.0143]

§ 14hb, 436         ARTEFACT  hue left  content lost  GPT-2   CoLA
v1                  0.030     0.032     0.13          3.842   0.798
v2                  0.037     0.000     0.10          3.834   0.807
spacy               0.030     0.000     0.38          3.836   0.809
LLM rewrite         0.174     0.014     0.11          3.823   0.810   (basic colour left 0.282)
v2 over the LLM     0.131     0.000     0.12          3.856   0.795
  v2 - v1           GPT-2 -0.008 [-0.013, -0.003]  CoLA +0.0092 [+0.0046, +0.0143]

R@1 of the member, arm 3s     siglip2                  pixel_nouns
v1 / v2 / spacy / A           0.227 / 0.231 / 0.231 / 0.223    0.307 / 0.309 / 0.307 / 0.313
v2 - v1                       +0.004 [-0.004, +0.013]  +0.002 [-0.008, +0.013]
spacy - v2                    +0.000 [-0.008, +0.008]  -0.002 [-0.011, +0.006]
v2 - A                        +0.008 [-0.034, +0.049]  -0.004 [-0.047, +0.039]
```

Readings:

* **The parse buys nothing.** Against v2, spaCy is +0.004 [+0.000, +0.008]
  on GPT-2 (worse) and -0.0003 ± 0.003 on CoLA. Both bounds sit under an
  eighth of v1's gain over the word filter (0.031 / 0.009). On content it is
  -0.002 [-0.011, +0.006]. And it costs words: 0.19 non-colour content words
  per caption on held-out, against v2's 0.03. A carrier noun goes with
  whatever hangs off it, so "accents on its head and shoulders" and "a
  glowing hue that stands out sharply" vanish whole. A misparse also breaks
  clauses the regex leaves intact ("The background, emphasizing ...").
* **v2's gain is mostly vocabulary.** v1 left a hue word in 10.8% of
  held-out captions, nearly all "blonde" ("a girl with blonde hair"), and
  v2 leaves none. The residue rules on top are real but small. On held-out,
  RESIDUE goes 1.4% -> 0.1%, GPT-2 -0.003 [-0.006, -0.001] and CoLA +0.0034
  [+0.0009, +0.0063]. Content holds within ±0.011.
* **v2's artefact rate on § 14hb rises from 3.0% to 3.7%.** That is three
  captions, and each is a colour phrase that names no colour, which v1
  deleted and v2 keeps on purpose: "a color palette dominated by tones",
  "each in a different pose and color scheme", "a limited palette of
  tones". § 14hc's regex counts a bare "tones" or "scheme" as residue. The
  sentences are intact, and the independent judges score v2 better.
* **Cleaning the LLM's leaks with the cut is worse than the cut alone**
  (13.1% artefacts, GPT-2 3.856). It adds the cut's residue to the LLM's own
  holes. LLM-on-residue is dead.

What the 25 unread held-out texts show:

* v2 is never worse than v1, except where "lighter red" / "darker brown"
  now goes with its value word ("the top and the bottom").
* That is right for a recolour, which can move value. It is wrong only if
  value is read as content.
* Left over: a predicate with a trailing complement still reads as a
  fragment ("Its fur with markings on the head"). A participle's second
  comma stays ("A mound of dirt, sits atop").
* Fixing either needs clause-level rewriting, which neither the cut nor the
  parse does well.

Adopted: v2 is `variants.uncoloured`. The vocabulary is
`variants.COLOUR_WORDS` = the 27 basic terms + `HUES`, and the tag filter in
`family_text` reads the same set. Nothing is stored, so nothing is re-run.

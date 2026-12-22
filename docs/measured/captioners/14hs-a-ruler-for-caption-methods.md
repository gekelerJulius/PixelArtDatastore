# § 14hs. A ruler for caption methods: a text judge with a shuffled floor on 1,000 corpus-drawn subjects sees ±0.035 where § 14hr saw ±0.07, and it moves three of § 14hr's readings (2026-10-09)

todo/139 compares texts that are not captions (a noun list, a neighbour's
caption) against captions, and § 14hr did it with `bench.subject_hit` on the
opus set. Three things were wrong with that ruler, each measured here.

## What was wrong

**The set is not the corpus.** The opus set was drawn 40 per source: 377 live
rows, 361 with a scorable label, and **none from pixilart or spriters**, which
are 76.5% and 16.8% of the gated live corpus. `merged` covers 68% of it.

**The budget was not equal.** Twelve words of a sentence are about six content
words; twelve words of a noun list are twelve guesses. At six content words
apiece on the 216 rows all five texts share:

| text | § 14hr, 12 words | 6 content words | 1 content word |
|---|---|---|---|
| `merged` | 0.602 | 0.597 | 0.356 |
| qwen3-vl | 0.560 | 0.560 | 0.324 |
| noun head | 0.583 | 0.458 | 0.171 |
| florence2 | 0.389 | 0.444 | |
| wd-tagger | 0.273 | 0.222 | |

**The lexical hit agrees with a person on 0.583** of the 115 opus-set captions
a person graded (`verdicts`; human yes 0.887). Those verdicts grade the whole
caption and pass every captioner at 82-91%, so they cannot rank methods
themselves; they are used here only to pick the scorer.

| scorer | agrees | yes when the person said yes | yes when they said no | yes on a shuffled pair |
|---|---|---|---|---|
| lexical, any content word | 0.583 | 0.569 | 0.308 | 0.042 |
| WordNet, wup >= 0.85 | 0.704 | | | |
| judge v1: "same thing?" | 0.922 | 0.990 | 0.615 | 0.25-0.39 |
| judge v2: v1 + the rules | 0.852 | 0.882 | 0.385 | 0.155 |
| **judge v3: name it, then compare** | **0.791** | 0.794 | **0.231** | **0.047** |

v1's 0.922 is leniency: it says yes to a quarter of captions written for
another image, and on a set that is 89% yes, always-yes scores 0.887. v3 is
the only one that is both closer to the person than the lexical hit and no
looser than it on shuffled pairs.

## The ruler (`bench.judged`, `pad bench caption a,b,c --set corpus --judge`)

* **Set**: `--set corpus`, 1,000 gated live family representatives drawn
  uniformly (`probes/corpus_subjects.py`), labelled by Opus from sheets of 20
  as `primary; alt; alt` - every name a reader might fairly give the subject.
  Every stage's text was then written for all of them, in the pipeline's
  order with qwen3-vl last, so `merged` here is production's: it did not read
  qwen3-vl. Coverage 99-100%.
* **Score**: `bench.JUDGE` (v3) on qwen3-vl through llama-swap, text only, the
  first `BUDGET` = 12 words of each text, answers cached per pair.
* **Floor**: the same judge on the next row's text. A rate is read above it.
* **Difference**: against a reference on shared rows, paired bootstrap. Its
  half-width is what the set can see: **±0.035 at n = 991**. ±0.03 would need
  about 1,350 rows.
* The lexical hit is printed beside it. Where the two disagree, read both.

Cost: 296-313 judge calls/min, **card 61% util, 125 W** - six short text
requests do not fill the card, so this is not a ceiling, and nobody has tried
to raise it. 6,175 calls for ten texts on the corpus set is 20 minutes with
the pipeline down; a re-run is free.

## What it reads (`probes/vector_text.py corpus`)

| text | subject | floor | lexical | minus `merged`, paired [95%] | n |
|---|---|---|---|---|---|
| `merged` | 0.741 [0.712, 0.768] | 0.037 | 0.831 | | 991 |
| qwen3-vl | 0.728 | 0.043 | 0.748 | -0.011 [-0.045, +0.023] | 991 |
| noun head, top 12 | 0.787 | **0.096** | 0.827 | +0.048 [+0.015, +0.084] | 955 |
| noun head, top 12, per-noun z | 0.703 | 0.027 | 0.821 | -0.036 [-0.071, +0.000] | 955 |
| noun head, top 1, per-noun z | 0.434 | 0.010 | 0.416 | -0.304 [-0.342, -0.264] | 955 |
| noun head, top 1 | 0.223 | 0.000 | 0.223 | -0.516 [-0.554, -0.480] | 955 |
| nearest `merged` neighbour's caption | 0.577 | 0.023 | 0.586 | -0.163 [-0.201, -0.126] | 991 |
| the same, cos >= 0.98 skipped | 0.576 | 0.023 | 0.585 | -0.164 [-0.201, -0.127] | 991 |
| wd-tagger | 0.532 | 0.051 | 0.419 | -0.209 [-0.246, -0.173] | 991 |
| florence2 | 0.510 | 0.030 | 0.549 | -0.230 [-0.264, -0.195] | 990 |

The opus set through the same ruler agrees in order and is twice as wide
(`merged` 0.652, qwen3-vl -0.051 [-0.106, +0.008], z top 12 -0.018
[-0.093, +0.053], n = 227-247).

* **qwen3-vl alone is equivalent to `merged` on the subject within ±0.046**
  (TOST at ±0.05 passes; ±0.03 does not). That is under half of what the
  merge was credited with over its inputs (+0.111, § 12b). The lexical hit
  says -0.083 on the same rows: `merged` repeats more of the label's words,
  it does not name the subject more often.
* **The raw top 12 nouns do not beat `merged`.** Their floor is 0.096: `head
  eye body arm` is accepted for one row in ten of someone else's picture.
  Net of floor it is 0.691 against 0.704. The standardised list has a
  caption's floor and reads -0.036 [-0.071, +0.000]: a tie to within 0.07,
  not an equivalence.
* **Standardising is worth +0.21 at top 1** (0.223 -> 0.434), not § 14hr's
  +0.035. The opus set has no pixilart; the corpus does.
* **wd-tagger is florence2's equal, not its inferior** (+0.021 between them;
  lexical had it 0.13 behind for writing `1girl` where the label says
  "woman").
* The neighbour copy stays ruled out, -0.163.

## What this ruler does not see

The subject only: relations, counts, facing and lettering are outside it
(todo/139's gap item 3). The judge is the model that wrote two of the texts
it grades; it reads text and never the image, the lexical column is the check
on it, and it still says yes to 23% of captions a person refused. The labels
are one reader's, from 20-up montage sheets.

Supersedes § 14hr's levels and its "+0.035 for z"; its orderings stand.

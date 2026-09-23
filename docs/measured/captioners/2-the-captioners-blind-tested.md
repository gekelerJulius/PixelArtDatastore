# § 2. The captioners, blind-tested (2026-09-02)


Protocol: select images by id and path only, never touching the caption
column; upscale nearest-neighbour onto mid-grey; each model sees only the PNGs
and commits captions *and* a confidence before any ground truth is read.
Subagents were given the files and forbidden from opening the store.

20 knownworld sprites, whose GT is a single known subject word. ✓ = names the
subject, ~ = right class wrong subject, ✗ = wrong:

| model | ✓ | ~ | ✗ | img/min | calibrated? |
|---|---|---|---|---|---|
| Claude Opus 5 | 14 | 4 | 2 | — | yes |
| Claude Sonnet | 11 | 4 | 5 | — | — |
| **Qwen3-VL-8B-Instruct Q8_0** | **11** | **5** | **4** | **97** | **yes** |
| Qwen3.6-35B-A3B (`qwen-daily`) | 8 | 7 | 5 | 56 | no |
| joycaption (8B NF4) | 7 | 5 | 8 | 39 | narrow |
| florence2 (stored) | 7 | 1 | 12 | ~410 | n/a |
| Claude Haiku | 4 | 2 | 14 | — | no |

img/min is wall-clock over the 20, including model load, for a ~15-token
caption — *not* the full `attrs` facet schema, so it is an upper bound on what
that stage would see. `attrs` today runs at 32-38 calls/min. 694k images at 97
img/min is 5 days; at 56 it is 8.6.

**Qwen3-VL-8B matches Sonnet at 97 img/min on our own card.** It is the first
local model in this table that could plausibly label the corpus. Confidence
varied (11 high / 5 medium / 4 low) and only one of the four outright errors
was marked high, which is the property that makes a labeller filterable.

**`qwen-daily` is not the model for this**, despite already being configured
and already being a VLM: 8/20, and it returned `high` on all 20. Uncalibrated
confidence is Haiku's failure mode, and a 35B MoE is the wrong shape for it —
Qwen3-VL is smaller, twice as fast and better. Its errors are also the fluent
kind: `paintbrush` for a greatsword, `donut with chocolate glaze` for a book,
`lime` for a slime.

**joycaption's failure mode is the opposite of florence2's**: where florence2
invents a specific wrong thing, joycaption retreats to `abstract geometric
pattern` (three times, for a face, a book and a stone) or reads an
anthropomorphic character into an object — `anthropomorphic figure with a
yellow torso` for a greatsword, `two characters embracing` for a priest. Eight
outright errors against florence2's twelve, but only seven right at 10x the
cost, and its confidence is compressed into `medium` on 16 of 20. The three it
marked `high` were all correct, which is honest but too rare to filter on.
This is the retreat the `attrs` merge prompt was written to stop, appearing one
stage earlier.

Both Qwen models were asked with `chat_template_kwargs: {enable_thinking:
False}`, as `attrs.ask` does. Without it `qwen-daily` spends the whole token budget
thinking and returns an empty string with no error — 20 blank captions at 4s
each, which looks exactly like a working run.

An earlier round on 20 pixelgpt sprites put Opus at 9/17 scorable against
florence2's 5/17. Read the Opus numbers as an upper bound: by then it had seen
this corpus all session, and it built the preprocessing the others consumed.

**Calibration is the axis that matters, not accuracy.** Opus's 12
high-confidence answers contained no outright error and both its wrong answers
were marked low. Haiku was confidently wrong — "emerald gem", "NPCs in robes",
"pink heart icon", all at high confidence. A labeller whose confidence tracks
its accuracy can be filtered; one whose doesn't cannot, and that single
property decides whether a model can supply supervision at all.

**Haiku also misattributed captions across ids** — the right set of shapes
bound to the wrong files. For a stage that writes rows keyed by `image_id` this
is the worst failure available: plausible text silently attached to the wrong
image, invisible to any check that only reads the text.

**florence2's failure mode is fluent invention**, unchanged from what prompted
`align`: "a long, pointed blade with a sharp point and a curved handle" for an
obsidian shard, "a person wearing a red dress" for a potion bottle, in the same
register as the flame it got right.

**wd-tagger is not usable as labels.** `caption.tagger` runs
`wd-eva02-large-tagger-v3` at `thresh=0.35` over 694,338 images and stores the
tag *names* only — confidences are dropped, so nothing downstream can filter by
them. It is a booru/anime tagger out of domain: one sprite is labelled `frog,
lizard, bulbasaur, lapras, elephant`, and roughly half of a hand-checked sample
carries at least one wrong tag. joycaption invents too and has only 350 rows,
so it was not in this test.

**Consequence.** No trustworthy fine-grained per-image text exists at corpus
scale *today*: `dataset` captions are 21,835, attrs facets cover 319 images,
florence2 and wd-tagger are model output, opengameart tags are pack-level. But
Qwen3-VL-8B changes the arithmetic — Sonnet-level accuracy at 5 days for the
whole corpus makes generated per-image text a real option rather than an open
problem, which is what TODO entries 11 and 12 were waiting on. Next step is to
score it against `align` on a random sample rather than the 20 hardest, and to
measure it emitting the actual `attrs` facet schema instead of a short caption.

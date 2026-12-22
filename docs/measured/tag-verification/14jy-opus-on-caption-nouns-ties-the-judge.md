# § 14jy. Opus 5.5 on the generator's caption nouns ties qwen3-vl's judge: +0.028 [-0.017, +0.074] at a matched absent rate (2026-10-22)

*`probes/claude_nouns.py`, entry 140 step 4. The owner's question was whether
Opus, best on the chip deck (§ 14fr, kappa 0.777), should label 5,000 of the
generator's training rows.*

The task: each content noun (`content_chips.nouns`) of a row's stored
qwen3-vl caption, "Does it contain <noun>?", with up to 3 missing nouns added.
Opus subagents saw each image composited on grey 128 and upscaled by
`caption.prepare`, 100 images per agent. The calibration was 129 cards whose
stored qwen3-vl nouns the owner had answered on entry 140's deck
(`probe:caption`). They were dealt unmarked, in two batches, before the
production pass was booked.

| | owner absent caught | owner present called absent | accuracy |
|---|---|---|---|
| Opus 5.5 | 38/65 | 19/298 | 317/363 = 0.873 [0.835, 0.906], kappa 0.547 |
| qwen3-vl P(yes) at 0.5 | 15/65 | | Opus +0.039 [-0.003, +0.074] |
| qwen3-vl at 0.975, Opus's absent rate | 33/65 | | Opus +0.028 [-0.017, +0.074] |

The intervals are paired bootstraps over images. qwen3-vl's numbers are
`caption_invented`'s cached judge on the same chips.

**On this deck the gap to qwen3-vl is § 14fr's size or nothing.** The upper
bound, +0.074, is about twice the 0.035 accuracy between Opus and Bonsai on
the chip deck. The lower bound includes zero once qwen's cut is matched. The
chip deck's kappa does not carry over. There 0.514 of chips were present and
half the deck was decoys. Here 0.82 are present and every noun is one a
captioner wrote, which is the harder half, though this run does not measure
why. A matched cut on qwen3-vl is free at ~30 req/s, and Opus
costs ~100k tokens per 100 images.

**The judge's cut was already high where it was used.** No stage runs the
judge. It exists only in `caption_invented`, and its filter cut where 0.80 of
the owner's present nouns survive, which on the judge alone is P(yes) < 0.997.
0.5 was only § 14fr's way of reading a yes/no for kappa. On all 2,016 of the
owner's chips on entry 140's deck, judge alone:

| cut | present dropped | absent caught |
|---|---|---|
| 0.5 | 0.058 | 0.376 |
| 0.9 | 0.098 | 0.508 |
| 0.975 | 0.127 | 0.583 |

So the stored qwen3-vl captions the LoRA trains on are unfiltered. That is
§ 14jj's result: the filter's held-out gain on them is -0.014 [-0.056,
+0.012], and Opus as the filter would add at most what the table above bounds.

Stopped at 400 production rows (owner, 2026-10-22): bench256's 256 reals
and then the next 144 rows of `iris_caption.rows()`, stored as `image_facts`
(`nouns:checked`, `claude:opus-5.5`): 105 of 1,141 nouns absent (0.092),
against the owner's 0.18 on the calibration cards.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/claude_nouns.py score

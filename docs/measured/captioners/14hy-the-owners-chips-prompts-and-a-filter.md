# § 14hy. On the owner's chips no prompt lowers invention per noun, the judge misses 0.62 of it, and a filter on the noun head + the judge halves it for 0.07 of the present nouns (2026-10-11)

todo/140 steps 1-3. `probes/caption_invented.py` (`deal`, `owner`, `filt`)
and `probes/caption_grounded.py` (the arms, `filter`), on 204 gated cards of
`merge_ablate`'s 1,000 rows (104 scene). **783 chips answered on 63 images,
281 absent**; an arm is read on the cards where every one of its nouns is
answered, so the rows below are different cards and the intervals are wide.

## The judge is an ordering, not a rate

| | |
|---|---|
| judge says no, owner says absent | 106/281 = **0.377 [0.320, 0.437]** |
| judge says no, owner says present | 24/502 = 0.048 [0.031, 0.070] |
| owner says absent, judge says no | 106/130 = 0.815 [0.738, 0.878] |

§ 14fr's 0.777 was on chips dealt from a vocabulary; on a caption's own nouns
the judge catches half as many. **§ 14hx's "corrected" column is withdrawn**
(its rates understate invention about 2.5x); its order stands.

## Prompts (step 3)

| arm | whole cards | nouns | absent per noun | absent nouns per caption | captions with one [95%] |
|---|---|---|---|---|---|
| stored qwen3-vl | 72 | 2.0 | 0.199 | 0.40 | 0.264 [0.167, 0.381] |
| strict | 56 | 1.7 | 0.227 | 0.39 | 0.214 [0.116, 0.344] |
| strict unclear | 47 | 3.5 | 0.256 | 0.89 | 0.383 [0.245, 0.536] |
| merge + image verify | 33 | 5.9 | 0.204 | 1.21 | 0.606 [0.421, 0.771] |
| merge + image | 32 | 6.2 | 0.237 | 1.47 | 0.750 [0.566, 0.885] |
| merge, all sources | 52 | 5.9 | 0.230 | 1.35 | 0.654 [0.509, 0.780] |
| merge, no qwen3-vl (the backlog's) | 50 | 7.3 | 0.310 | 2.26 | 0.840 [0.709, 0.928] |
| long strict verify | 21 | 11.5 | 0.336 | 3.86 | 1.000 [0.839, 1.000] |
| long strict | 21 | 12.3 | 0.372 | 4.57 | 1.000 [0.839, 1.000] |

No instruction ("do not invent", "say unclear", thinking, a recheck turn)
moves the per-noun rate off ~0.20-0.25; no bound is claimed at these counts.
Length does: the long arms are 0.34-0.37 and every one of 21 carries an
invention, so they left the deck. Today's merge is the worst short text.

## Which score finds them (step 2)

AUC, owner-present over owner-absent, pooled, 1,000 bootstraps over images.
No scorer saw the label.

| scorer | chips | AUC [95%] |
|---|---|---|
| qwen3-vl judge P(yes) | 783 | **0.837 [0.804, 0.870]** |
| noun head on the stored vector, `feature` | 724 | 0.783 [0.744, 0.818] |
| noun head, `plain` | 724 | 0.779 [0.742, 0.814] |
| arms writing the noun (of 17) | 783 | 0.731 [0.694, 0.766] |
| other captioners writing it (florence2, wd-tagger) | 783 | 0.643 [0.595, 0.683] |
| zero-shot SigLIP2 | 724 | 0.590 [0.512, 0.667] |

On the 724 chips every scorer reads (0.330 absent), absent among the nouns
kept at a fixed share of the present ones:

| present kept | judge | head `plain` | head + 4 x judge |
|---|---|---|---|
| 0.95 | 0.243 | 0.291 | 0.245 |
| 0.90 | 0.214 | 0.264 | 0.210 |
| 0.80 | 0.187 [0.153, 0.224] | 0.190 | **0.164 [0.131, 0.201]** |

The head is a matmul and nearly the judge; agreement between captions is the
weakest signal that is one.

## The filter as an arm

`caption_invented.cut` at 0.80 of the present nouns (head + 4 x judge < 2.104;
judge alone < 0.997 outside the head's 2,000 nouns). `drop` deletes the
sentences holding a cut noun, no call; `filter` hands the cut nouns back to
qwen3-vl with the image, two rounds (102-202 rows/min, card 93-95%, 181-191 W,
pipeline stopped). Paired, on the cards whole for the arm and its base:

| arm | cards | absent per noun | present nouns per caption | captions with one [95%] |
|---|---|---|---|---|
| stored qwen3-vl filter | 72 | 0.199 -> **0.121** | 1.62 -> 1.51 | 0.264 -> 0.167 [0.089, 0.273] |
| stored qwen3-vl drop | 72 | 0.199 -> 0.062 | 1.62 -> 1.06 | 0.264 -> 0.069 [0.023, 0.155] |
| merge + image filter | 31 | 0.218 -> **0.136** | 4.74 -> 4.52 | 0.742 -> 0.516 [0.331, 0.698] |
| merge + image drop | 32 | 0.237 -> 0.096 | 4.72 -> 2.66 | 0.750 -> 0.250 [0.115, 0.434] |

* **The rewrite keeps the content the cut would have cost**: 0.07 and 0.05 of
  the present nouns lost, not the 0.20 the cut flags, for ~0.4 of the
  inventions gone. It is the first arm under stored qwen3-vl per noun.
* **`drop` is cleaner and costs the caption**: 22 of 204 stored captions and
  50 of 204 merges lose every sentence.
* **Read with two caveats.** The cut's two numbers were placed on these chips.
  And a rewrite's new noun is unanswered (8 and 11 chips), so a card that
  gained one is not whole yet: the filter rows lean to rewrites that added
  nothing until the owner answers them.
* **Superseded in part by § 14jj (2026-10-18).** On cards the cut never saw,
  the stored qwen3-vl filter is -0.014 [-0.056, +0.012], not this table's
  -0.078, while merge + image holds at -0.057 [-0.086, -0.030].

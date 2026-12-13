# § 14jl. The text run's pair cache is stale, and rebuilding it is ~80 min of card, not 3.2 h (2026-10-19)


`finetune.train` (the text run behind `emb_pixel`, § 4 / § 4b) trains on
`trainpairs.npz`, which `pad finetune --build` writes: every human-written
text in the store scored against its image and 32 random ones, kept at rank
>= 0.9 and 8 images a text. **The file on disk is the 2026-09-06 build, and
the next text fine-tune has to rebuild it first** (TODO entry 152).

**Stale by half.** 537,150 of its 1,081,267 pairs are on images that are no
longer live. The old `dataset()` crashed on a KeyError for an id it could not
find, and would have trained on retired rows for the rest; it now refuses the
file with this count and the command that rebuilds it.

**The build had grown ninefold, and most of it was retired rows.** Started
on 2026-10-19 with the pipeline stopped and llama-swap still holding 6.4 GB,
it read **27,260,048 candidate pairs** (1.08M in September) over
**10,272,277 distinct texts**, and the text tower ran at **~890 texts/s at
100% and 200 W** - 3.2 h before the negatives pass. It was stopped at 75k
texts. Titles were 23,900,890 of the rows, and 18.0M of those sit on retired
images: `score()` dropped a row with no live vector only *after* its text had
been through the tower.

| source | rows, any state | rows, live and gated |
|---|---|---|
| title | 23,900,890 | 5,841,141 |
| artist | 3,282,241 | 2,805,414 |
| dataset | 71,259 | 81 |
| alt | 17,392 | 15,906 |

`SOURCES` now joins live rows past both gates (CLAUDE.md's rule for a training
set), so the build encodes **~4.22M distinct texts (live, before whitespace
normalisation): ~80 min at the measured rate**, then the negatives pass over
~8.66M rows. The output is the same pairs `score()` would have kept less the
handful the medium gate holds back, since a retired row never had a live
vector to score against. The held-out yardstick is untouched (`HELD_OUT` is
by source and split, and pixelgpt's 81 live `dataset` rows show how little of
it the gate leaves to train on anyway).

**It would also have been oom-killed.** `score()` read `emb_image` into
Python lists of float32 - written for 845k rows, and the table is ~23.4M rows
of every state now, ~100 GB. It reads the live matrix through `dupes.vectors`
onto the CPU (5.9M x 1152 fp16, 13.5 GB) and sends one 8,192-row chunk's
gather to the card.

**Not measured:** the negatives pass's rate on the CPU-resident matrix, and
whether ~4.2M mostly-title texts are worth 80 minutes - September's build kept
194,937 pairs, and a title is weaker supervision than the captions § 4 was
measured on. Two cheap things before booking it are in entry 152.

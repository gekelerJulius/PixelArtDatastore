# § 14be. `notpix` is nearly blind to what the hand-rejects actually are, and the neighbour ranking cannot be read until the cleaner's damage is out of the vectors (2026-09-08)


486 `manual_review` rejects, embedded from their own files on the E-cores with
the pipeline up (~25 minutes for 486, because a dozen of them are 100-150 Mpx
originals and `caption.prepare` decodes before it caps). `ingest.retire` drops
a rejected image's vectors and must, so this is the only way to have them.

**What they are.** The 195 rejected within one hour today are one visual class:
fractal noise, glitch dumps, per-pixel colour mush, dithered gradients with no
subject. Nothing in `features.reject` can see it - that rule fires only on
`sha256` placeholders, `< 16px`, fully transparent and one-colour images, all
of which are "no content at all" by construction.

**`notpix` is not the instrument for it either.** Scored from the same vectors
against 8,000 kept images the cleaner never touched, the column separates these
rejects at **AUC 0.6594**; against the 50,000 stored `stats.notpix` scores that
survive the repair it is **0.7326** (0.6693 when first measured, against a
sample that still contained the damaged rows - the number will move again when
the GPU re-scores the 222,804). The same column scores 0.92-0.95 on
photographs, 3D screenshots and digital paintings (§ 4e). At the queue's own
cutoff of 0.000 it flags **18.9% of the rejects against 7.6% of the corpus** - a
factor of two and a half, not a filter; at `FLOOR`, 0.8% against 0.51%. The
prompt list enumerates fifteen kinds of negative and none of them is "noise",
which is what an open-set list looks like when the set it missed shows up.

**Teaching it the class is worth 0.04 and is not worth doing.** Seven candidate
phrases - "random colourful noise", "a fractal", "an abstract texture", "glitch
art", "a dense field of coloured dots with no subject", "a colourful gradient
with no subject", "a photograph of a knitted or woven fabric" - added
individually move AUC from 0.6594 to between 0.6600 and 0.6824; all seven
together reach **0.7007**, and take the fraction of the corpus above 0.000 from
13.84% to 14.36% with them. That is not enough to be worth invalidating 1.03M
stored scores and the operating point entry 13 is collecting labels against.
Ruled out, with the bound.

**And a third of what this "class" is, is our own bug.** Of the 200 most
recently hand-rejected images, **137 were shown to the reviewer as the old
cleaner's output rather than as themselves** (old grid k > new k). It is visible
in the axes: the 200 are *low* on entropy (p50 1.00 against the corpus 2.55),
colourfulness and saturation and high on `dom_share` (AUC 0.7878, the only axis
above 0.65) - the profile of a near-empty canvas, not of the colourful noise the
newest ones plainly are. `pad restore --reason manual_review` puts all 486 back
to be judged on the repaired files; nothing here decides that for the reviewer.

**The neighbour ranking is built and cannot be evaluated yet.** `pad
reject-like` scores every kept image by cosine to the nearest rejected one.
Two things came out of the first run. The cosine does not transfer: the corpus
sits at p50 **0.827**, p99 0.966 against these 486, so a 0.85 "cutoff" names
403,376 images and 0.95 names 47,030 - the command therefore keeps a **count**
of the ranking, not a threshold. And the top of the ranking is not the class at
all: the first two dozen are `true_colors = 1` rows - **10,177 images in the
corpus are a single colour after cleaning, and every one of them had more than
one colour at ingest** (§ 14bd). They are blank, their vectors are
interchangeable, and one blank reject pulls all of them to cos 0.9998. Reading
this ranking before entry 34's repair and the re-embed behind it would be
reading the cleaning bug.

The measurement to make afterwards is entry 35's: precision of the first 100
candidates, which is also the number entry 13 never got for `notpix`.

`probes/reject_class.py` (`--notpix`, `--prompts`, `--axes`, `--damaged`).

# Pictures past 512 px (added the same day)

previous: [What was checked and kept](03-what-was-checked-and-kept.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [What to watch in the
run](05-what-to-watch-in-the-run.md)

The 16-512 px query left out **247,104** lossless, gated, captioned images: 132k up to 1024 px, 201k up to 2048.
They are what the generator is for. Of the owner's rated 5s, 251 of 1,387 are 512-1024 px and 213 are larger (34%),
and of the 4s, 230 and 157 of 1,811 (21%).

They now train as **one 512 crop each** (`corpus(big=True)`, `BIG=1`), at a uniform offset seeded by the image's id,
cut on the native grid and never resampled. That is a grid-aligned crop, which is inside the medium (CLAUDE.md). Stored
whole they would be 658 Gpx, about 2 TB on a disk with 961 GB free. One fixed crop each is about 190 GB, so online
random crops were not an option. Shrinking them is not an option either: NEAREST downscaling deletes pixels.

A crop's caption still describes the whole picture, and random crops in training are how SD 1.5 learned to cut off
heads. SDXL (2307.01952, Sec. 2.2) fixes it by conditioning on the original size and the crop's top-left corner,
then asking for crop (0, 0) at inference. Our only conditioning is text, so the same two facts go in the caption:
` A 512x512 crop at x 340, y 96 of a picture drawn at 1400x900 pixels.` A prompt with no such line asks for a whole
picture, which is the inference-time crop (0, 0). Crops are never flipped, because the line names the x offset.
The crop rows come after the <= 512 rows, so the text cache built without them is a prefix that `text_cache`
extends. That is about 11 minutes at the 380 captions/s the first build ran at.

What crops cannot do is teach the layout of a whole 1000 px scene, since the model never sees one. Generating at
that size is a second stage, a fine-tune with buckets past 512. At patch 8 a 1024² canvas is 16k tokens, twice
BATCH_TOKENS. The crops give that stage a start that has already seen the big scenes' textures, palettes and
dithering.

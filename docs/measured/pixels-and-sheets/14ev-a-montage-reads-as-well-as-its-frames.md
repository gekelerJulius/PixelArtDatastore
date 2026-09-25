# § 14ev. A montage reads as well as its frames, at a fifteenth of the cost; the captioners were describing the grid (2026-09-25)

TODO entry 95 asked whether a sheet or a GIF montage, which every model sees as
one image since entries 66 and 74, loses anything against the cells it is made
of. `probes/sheet_cells.py`, 300 items (150 sheets, 150 montages, 50 per
cell-count stratum 2-4 / 5-16 / >16), 5,139 cells, nothing written to the
store's tables. The heads arm is widened to every labelled montage with >= 2
drawn cells: 884 items, 876 of them montages.

## SigLIP2: the heads cannot tell whole from cells, and one frame loses

AUC of the medium head's P(pixel) and of the reject gate, over the labelled
items. Each cells arm is paired against the whole vector, 95% bootstrap CI.
"random" is one keyframe drawn at random. "frames" scores every keyframe as its
own artwork, which is what cutting would store.

```
               n  pos   whole   mean cells        one random        every frame
medium gif   737  614  0.9679  +0.0015 [-.0105,+.0135]  -0.0065 [-.0256,+.0091]  +0.0015 [-.0128,+.0169]
reject gif   750  159  0.9943  -0.0101 [-.0209,-.0020]  -0.0134 [-.0249,-.0044]  -0.0209 [-.0385,-.0078]
```

The montage is never worse. It is better on the reject gate against every cells
arm, with the interval above zero, and on medium the whole interval sits inside
entry 49's +0.011 bar. Sheets are n=8 and n=6 labelled items and say nothing:
the medium and reject labels are almost all on GIFs.

## The cost of cutting

Wall time for the same 300 items, whole against per cell, with the per-cell
outputs merged back into one caption by qwen3-vl:

```
wd-tagger    33s whole    93s cells              2.8x
florence2    40s whole   434s cells + 292s merge 18.4x
qwen3-vl     81s whole  1028s cells + 193s merge 15.0x
```

So a cut needs a large caption win to pay for itself. The blind A/B deck for
that (`/ab`, 300 cards) was built and will not be labelled: the owner declined
the 300 cards once the heads result was in, so the caption half of the entry is
closed on cost rather than on a win rate. Keep whole.

## What the deck did show: the captions describe the grid

Reading the whole-image captions for the deck turned up a failure that neither
arm fixes. Asked the single-image prompt, qwen3-vl answered a montage with
"four views of a pixelated character sprite" plus the grid it could see. florence2
miscounts the cells outright: "a set of nine" over 7 and over 11 cells, "four
illustrations of a snail" over 5, "six pixelated characters" over one character
in 6 frames. The geometry is already known (`image_side.meta->'grid'`, where
`cells` is written only by `clean.montage`), so it is now stated rather than
asked:

* **qwen3-vl** (`caption.prompt_for`): "This image is an animated GIF shown as
  11 keyframes, laid out left to right and top to bottom in 3 rows of 4". The
  model is then asked for the subject as seen in the first frame and one
  sentence on what happens across the frames, and told not to count. Sheets get
  the same with "how the cells differ". On 12 live montages the answers became
  "A snail crawling right", "explosion erupts and dissipates" and "yellow
  character waving, raises and lowers its right arm". One answer was still pure
  layout ("900 creature icons in a 30x30 layout"), and a few sheet captions
  still open with "the four cells".
* **The merge** (`attrs.build_prompt`) gets the same sentence as a measured
  fact, and is told never to state a count. florence2 and wd-tagger take no
  instruction, so this is where florence2's miscount is overruled.

The 59,244 live montages whose merged caption predates this keep it until an
`attrs --redo` over grid rows is run. That pass is not booked.

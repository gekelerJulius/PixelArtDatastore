## 95. Do the models read a sheet or a montage as well as they read its cells?

* **Status quo** - a sheet stays whole since entry 74 (`images.sheet` = cells,
  the grid in `meta.grid`) and a GIF with >= `clean.MIN_KEY` keyframes becomes
  a montage of up to 25 frames (entry 66). So qwen3-vl, wd-tagger, florence2
  and SigLIP2 each see *one* image holding up to hundreds of sprites, and
  nobody has measured what that costs. The two plausible failures: a tagger
  whose probabilities are calibrated on single subjects dilutes each sprite
  below its threshold, and a VLM captions "a sprite sheet of characters"
  where the cells would each have got a real caption. The flip side is known
  too: cutting made 1.43M cells to clean, embed and caption, 17.8% of the
  corpus's work (entry 74), so per-cell is only worth its cost where whole
  demonstrably loses.
* **Improvement** - 150 sheets (`sheet > 0`, stratified by cell count 2-4 /
  5-16 / >16) and 150 multi-keyframe GIF montages. Each model is run twice:
  whole, and on the cells (`groups.cells` from `meta.grid`, or the
  keyframes), with the per-cell outputs merged (union of tags above
  threshold, captions through the existing merge). A person gets both
  versions of each item side by side, blind to which is which, and answers
  "which describes what is drawn better / tie", plus a count of
  hallucinated subjects. Report for each model (and for sheets and GIFs
  separately) the whole-vs-cells win rate, with a 95% interval, and the
  per-image cost ratio. **Keep whole** where cells win by < 10 points and
  the interval includes it. That bound is a quarter of the gap entry 74
  would need to justify a 17.8% work increase. **Cut for that model only**
  where cells win with the interval above zero. For SigLIP2, instead of the
  deck: the medium and suspects heads' AUC on whole vs mean-of-cells vectors
  over the labelled sheets, against entry 49's +0.011 bar.
* **Code ready** - partial. `groups.cells` and `clean.keyframes` produce the
  inputs, and every stage's runner can be called on a path list. What is
  missing: a probe in `probes/` that runs both arms, and the blind A/B deck
  (the `/pairs` page's layout is the closest existing one).
* **Time** - ~3h of code; card for about 300 x (1 + mean cells) calls per
  model, roughly 1-2h at the measured stage rates; ~300 cards of a person's
  time.

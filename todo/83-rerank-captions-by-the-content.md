## 83. Rerank sampled captions by the content-only image-text cosine

* **Status quo** - best-of-n is the cheapest quality knob a frozen captioner
  has, and it is unusable here: the image-text cosine ranks a right caption
  above a wrong one at **AUC 0.378** - below chance
  (`probes/caption_cos_gate.py`, entry 79). Nothing in the pipeline can pick
  between two candidate captions, so `caption` takes the first sample and
  `align` scores sources against each other rather than samples against one.
* **Improvement** - re-measure that AUC with the named axes projected out of
  the image side before the dot product. The hypothesis is specific: a caption
  never says what palette the sprite uses, so the 0.526 of image-vector energy
  that is colour (§ 14ed) is pure noise against the text tower, and a medium
  word in the caption matches every image in the corpus equally (§ 14ec). This
  is the *image-text* question, and § 14ee only answered the image-image one -
  the colour projection was flat for neighbour ranking, which lowers the prior
  here but does not settle it, because the nuisance being removed is one the
  text side genuinely cannot see.
* **Yardstick** - the same non-circular AUC on the same pairs, at matched
  ranks, with a random-orthonormal control (§ 14ed) - it is a gate, not a
  project. **Above ~0.7 and best-of-n is free quality on the serving path;
  still below chance and the whole reranking idea is dead** and becomes a line
  in the ruled-out list. Then, only if it clears: subj@12 over n samples
  against n=1, paired over images.
* **Code ready** - **yes** for the gate. `probes/caption_cos_gate.py` produces
  the AUC and `probes/colour_axes.py` the basis; the projection is one line
  between them. The sampling arm does not exist.
* **Time** - ~1h of CPU for the gate. It reuses stored vectors and stored
  captions and needs neither the card nor the pipeline stopped.

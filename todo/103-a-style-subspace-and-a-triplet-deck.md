## 103. A style vector: from reference images or an author's name, apart from content

* **Status quo** - style is a generator conditioning input (the owner's goal:
  a content description, an artist style given as **several reference images
  or one or more author names**, plus mood and perspective), and nothing
  represents it. `attrs`' `style` column names the medium, not the hand
  ("pixel art" 1,085, "pixel art sprite" 744, "8-bit pixel art" 301), and a VLM
  cannot name an artist's hand in words. The one measured style signal is
  author retrieval: VISReg stacked with SigLIP2 is **+.037 [+.033, +.041]
  mAP@10** on held-out authors (entry 98). But author is a confounded proxy
  both ways: artists redraw their own subjects, so part of that is content;
  and one artist can draw in several styles, so same author is not always
  same style. Palette is part of a hand and is already its own subspace
  (§ 14ed); content has no linear span to remove (§ 14fd, entry 81 ruled out).
* **Improvement** -
  1. **A style triplet deck** (owner, 2026-09-27): "Which of B and C is closer
     in style to A?" with three keys - **B**, **C**, **all different**. "All
     different" is an answer, not a skip: it is a negative for both pairs, so
     the deck yields pair labels as well as orderings. B and C are drawn from a
     mix, so every candidate representation is on trial: same author with
     different content (by caption), SigLIP2 neighbour, stacked neighbour,
     random. Scheduled by entry 99.
  2. **The style subspace**, entry 82's recipe: directions that separate
     authors, fit over `[siglip2, visreg]` after projecting out palette (§ 14ed) -
     content cannot be projected out (§ 14fd), so same-subject authors are the
     confound the triplets have to catch - author as the free training signal and the
     triplets as the eval only. Palette stays a separate knob for the
     generator.
  3. **Conditioning shape**: several references -> the mean of their style
     vectors; an author name -> that author's prototype (the mean over their
     images, or per-cluster prototypes where the triplets show one author has
     several styles).
* **Yardstick** - triplet accuracy on the non-"all different" cards and AUC
  for "all different", against SigLIP2 alone, stacked, and author-supervised
  unprojected, paired over triplets. And the leakage half: KnownWorld class
  cat@1 from the style vector must fall to chance, or it is still content. The
  deck also measures the owner's doubt directly: the "all different" rate on
  same-author pairs is how often same author is not same style.
* **Code ready** - no. Author metadata, both vectors for the labelled rows
  (`probes/visreg_eval.py`), the palette projection and the `/pairs` two-image
  card as a UI starting point exist.
* **Time** - the deck ~half a day; the subspace ~a day of CPU work; it no longer
  waits on entry 81 (§ 14fd). Whether entry 98's corpus-wide store is worth its
  day is decided here.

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

**2026-10-03 - part 1 built: the triplet deck is dealt, 360 cards at `/style`.**
`probes/style_triplets.py --draw` deals from held-out pixilart authors (VISReg
never trained on them), one image per variant family, at most 10 per author,
**train and middle tier only**. The held-out authors' images are 65% reject
tier, which the captioners skip: there is no caption to tell same-author content
apart there, and the generator will never see those images. That leaves 11,156
images from 2,445 authors. Each anchor gets two of four arms, cycled so each of
the six arm pairs is a sixth of the deck, with sides shuffled:
`author` (same hand, the image whose florence2 caption is furthest from the
anchor's, through `emb_text`'s Qwen3-Embedding: `emb_text` itself covers 8
of these images), `siglip2` and `both` (nearest neighbour by another author,
SigLIP2 alone / stacked with VISReg `step-0070600.pt`), and `random`. The
card (`image_facts` `style:card`, source `deal`, on A) stores the cosines of
A to B and C under siglip2, visreg, both and text, so `--tally` needs no
vectors. It prints each arm's chosen and all-different rates, triplet accuracy
per representation with its paired bootstrap against SigLIP2, the
all-different AUC, and the owner's doubt directly: how often same author is
called all different. The size was written before any answer: ~320 decided
cards for +-0.05 at 0.7. The page is `/style` (keys b / c / n, s to skip), in
the top bar. The answer is `style:triplet` (source `human`). Dealing on cores
8-19 took ~5 min, most of it VISReg on the CPU. `visreg._loader` pinned memory
even on the CPU, which is an OOM on a full card. It pins only on CUDA now.

Left: the owner answers the 360 cards. Then `--tally`, and part 2 is fit to
the answers.

**2026-10-17 (§ 14je)** - a model on the 10 answered triplets with files on disk: 7/10 [0.348, 0.933], no reading. The deck stays the owner's.

# § 14gp. SigLIP2's squash costs a non-square sprite nothing measurable: on 1,549 non-square proved-family images, padding to a square is -0.0032 [-0.0136, +0.0071] top-1 against it and NaFlex without resampling -0.0039 [-0.0168, +0.0084]; no prep clears entry 94's +0.02 gate on two sets (2026-10-03)

Entry 94 asked two questions. Does patch14-384's squash to 384x384 cost a
non-square sprite something? And was NaFlex (patch16, native aspect) retired
before anyone tested it on that? `probes/aspect_prep.py` ran four preps on
cores 8-19 beside the pipeline. Each set is scored by retrieval
(`bench.retrieval_hits`) over the whole set, then split by aspect, using
facets' 0.95-1.05 square band read off the file. Each prep is paired against
(a) with `embed_prep.boot`, 2,000 draws over items.

* **a, squash.** The stored path: `caption.prepare`, then the patch14-384
  processor.
* **b, pad.** `prepare`, padded to a square with grey 128, which is 0 after
  the processor's normalisation, then the same processor.
* **c, naflex.** As benched in August: `prepare`, then the NaFlex processor,
  which resamples BILINEAR to fit 256 patches.
* **d, naflex aligned.** The native file, enlarged NEAREST by the largest
  integer k whose grey-padded sides are whole multiples of 16 within 256
  patches, passed with `do_resize=False`, so nothing resamples. A file
  bigger than 256 patches at k=1 takes (c)'s path. On variants that was
  705 of 3,002 files; on the other two sets it was none.

```
variants (proved families): 3,002 images, 1,269 families, 1,549 non-square
              top-1 vs (a)                 mAP@10 vs (a)
 all  b  -0.0010 [-0.0063, +0.0040]   -0.0018 [-0.0049, +0.0012]    (a) 0.8738
      c  -0.0033 [-0.0117, +0.0053]   -0.0035 [-0.0087, +0.0017]
      d  -0.0017 [-0.0103, +0.0067]   -0.0006 [-0.0061, +0.0048]
 non- b  -0.0032 [-0.0136, +0.0071]   -0.0040 [-0.0101, +0.0018]    (a) 0.8638
 sq.  c  -0.0039 [-0.0168, +0.0084]   -0.0048 [-0.0119, +0.0022]
      d  -0.0039 [-0.0168, +0.0084]   -0.0042 [-0.0118, +0.0030]
pixelgpt test split (24x24, all square): 657 images, 131 categories
      b  +0.0000 (pad is a no-op on a square)                        (a) 0.3333
      c  +0.0076 [-0.0167, +0.0320]   +0.0030 [-0.0133, +0.0206]
      d  +0.0183 [-0.0076, +0.0441]   +0.0126 [-0.0041, +0.0298]
asset directory: 143 images, 8 classes, 3 non-square
      b  +0.0000 [+0.0000, +0.0000]   -0.0017 [-0.0062, +0.0020]    (a) 0.8741
      c  +0.0559 [+0.0140, +0.0979]   +0.0320 [+0.0101, +0.0546]
      d  +0.0280 [-0.0280, +0.0839]   +0.0013 [-0.0320, +0.0352]
```

**The squash is not what costs.** The aspect question can only be read on
variants, the one set with non-square images in number. There, every
alternative is a hair *below* the squash, and the best upper bound for any
alternative is +0.0084 top-1. That is under half of the +0.02 the gate asks
for. Padding keeps the drawing's proportions and loses a third of the
encoder's resolution to grey, and the two cancel to nothing.

**Not resampling is not what costs either.** On variants' non-square images,
(d) equals (c) to four places. On pixelgpt, (d) is ahead of (c) by +0.011 in
point estimate only, and both intervals cross zero. The blur that (c)'s
processor adds to our NEAREST upscale does not show up in retrieval.

**What (c) wins on the asset set is the model, not the aspect.** It wins
+0.0500 [+0.0143, +0.0929] on the 140 *square* images. This reproduces
August's +0.052 class@1 with an interval. But the set is 8 classes from one
game, and the same model is +0.0076 [-0.0167, +0.0320] on pixelgpt, where
August said +0.022. One set of three is one short of the gate. Entry 37's
precedent also holds: a retrieval gain buys nothing unless a head that reads
the vectors moves, and § 14ae found NaFlex tied on the one head it was asked
about.

**Kill.** No prep beats (a) by at least +0.02 with its lower bound above
zero on two of the three sets. So the head refit, the re-embed and the
content step are not booked. The content step on entry 101's chip deck was
already behind § 14gg, which found that the stored vector is not shown to be
what the noun head lacks. Entry 94 put it "with the corpus bench", and that
bench is now killed with it. For entries 90 and 92, which embed generated
samples fresh: (d) is not better than (c), so the generator has no prep to
inherit.

**Cost.** On 12 CPU cores, patch14-384 ran 0.44-0.95 img/s and NaFlex
3.1 img/s, because 256 patches is fewer tokens than 729. Vectors are cached
per (set, prep) in `probes/aspect_prep/`, which is untracked, so a rerun
only re-scores.

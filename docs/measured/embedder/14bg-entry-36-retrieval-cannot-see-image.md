# § 14bg. Entry 36: retrieval cannot see the image tower at all, and the duplicate cosine goes 0.4505 -> 0.8393 (2026-09-08)


Entry 36 asked for a number about `emb_pixel_img` that is not the objective it
was trained on. Two instruments, both on the E-cores with the pipeline up
(`PAD_DEVICE=cpu`, cores 8-19, § 14b).

**The bench the entry prescribed sees nothing.** `pad bench embed
siglip2,pixel_img`, 500 pixelgpt sprites:

| model | cat@1 | cat-mAP | fam@1 | fam-mAP |
|---|---|---|---|---|
| siglip2 | 0.186 | 0.250 | 0.310 | 0.397 |
| **pixel_img** | 0.194 | 0.246 | 0.312 | 0.383 |
| siglip2+pixel_img | 0.200 | 0.257 | 0.316 | 0.395 |

The entry's yardstick was "cat@1 and fam@1 no worse than siglip2" and it is met
- so the -0.0103 of fine grain (§ 14bi) does not show up as a
retrieval loss and the cutover is not dead on this. But the entry also expected
the margin's 40.0% -> 26.7% to *appear* here, and it does not: +0.008 and
+0.002, with both mAPs slightly down. **The bound:** one arm's 95% interval at
n=500, p~0.19 is +-0.034, and that is conservative because both models are
scored on the same 500 images. The scale it is a fraction of is this same
instrument's own: the **text** tower moved cat@1 0.188 -> 0.230, **+0.042**
(§ 14ax's table). So a text-run-sized gain would have been visible and is not
there; anything under ~0.03 this probe cannot see. That is now twice `pad bench
embed` has failed to resolve a fine-tune - § 14ax for a reason specific to
`--freeze-image`, and this one for plain lack of power - and the honest reading
is that 500 sprites is not the instrument for an embedder change of this size.

**The other instrument does see it, at 0.34 of AUC.** `probes/dupes_sep.py`
re-asks § 13 on § 13's own population - dhash pairs whose stored cosine is
above 0.98 - classified by `variants.relation()`, which proves `copy` and
`recolour` from the files. 1,171 pairs / 2,166 images, held out (below):

| | AUC exact-relation vs not | recolour p50 | moved p50 |
|---|---|---|---|
| `emb_image` (SigLIP2) | **0.4505** [0.4142, 0.4877] | 0.98402 | 0.98474 |
| `emb_pixel_img` | **0.8393** [0.8145, 0.8640] | 0.99188 | 0.98210 |

**§ 13 is not merely reproduced, it is sharpened.** That section said the four
classes are identical to five decimal places and quoted no bound; with one, the
old vectors are **significantly below chance** - a proved recolour sits very
slightly *further* apart than a pair that merely moved. The new tower clears
0.81 at the bottom of its interval, and it does it from both directions:
recolours pull together (+0.0079 p50) and moved pairs push apart (-0.0026).
This is a stage-level result and not the training objective - `dupes` is the
first of the seven judgements entry 36 named to give an answer.

**Three corrections the number needed before it could be quoted, each worth
more than a decimal place.**

* **Held-out is not optional here.** `pixel_img` trains on `variants`
  positives, which are proved copies and recolours - the same class this probe
  scores. Drawn from the corpus at large the AUC is **0.9094**; restricted to
  pairs the run cannot have seen (`variant_id % finetune.MARGIN_MOD = 0`, or no
  `variant_id` at all) it is 0.8393. **0.07 of that headline was the training
  set**, and the first draw's baseline moved too (0.6095 vs 0.4505), because
  contaminated positives are also *easy* positives.
* **`relation()` has three outcomes, not two.** `"different canvas"` is what it
  says when it could not compare the files at all - shapes differ and
  `_unscale` found no integer factor - and scoring that as a proved relation
  put 27 of 63 "positives" in the arm on the first held-out draw. It is now in
  neither arm and the probe prints how many it dropped.
* **A proved relation is only ~9% of the held-out band**, so an unstratified
  400 pairs is 36 positives and a CI spanning chance ([0.336, 0.548]). The draw
  is stratified on equal `shape_sha`; the labels still come from `relation()`
  on the files and an AUC does not move with the class ratio, so only the
  sampling changed - 342 positives for 2,166 images instead of 36 for 782.

**`pair_verdicts` can never be an instrument of this kind, and that is
structural.** 108 hand-typed pairs, **3 with both sides live**. *(Both counts
are wrong - the join missed every cleaned image. § 14bj has 82 of 166, and
this paragraph's conclusion does not survive it.)* /pairs is the
view where a person names a pair *and retires one side of it*, so a labelled
pair has a retired member by construction and `ingest.retire` drops its
vectors. `frame` is written down nowhere else - a GIF is one `images` row - so
the animation-frame class of § 13's table cannot be scored against any stored
vector at all. Anything that wants it has to embed the retired files, the way
`pad reject-like` does.

**A control, for what the probe is worth.** Off the band, on pairs proved from
the signature columns corpus-wide (400 each), SigLIP2 already separates
cleanly: copy p50 1.00000, recolour 0.94830, different 0.66822, AUC 0.9997. The
band is hard *because* it was selected by cosine, which is the whole reason
§ 13's table reads the way it does. The copy class there is byte-identical
after cleaning, so its 1.00000 is a wiring check and not a measurement.

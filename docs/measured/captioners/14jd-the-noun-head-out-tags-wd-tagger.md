# § 14jd. The stored noun head's sigmoid at 0.35 tags better than wd-tagger at its own 0.35 on the owner's content chips: precision 0.877 against 0.753, +0.124 [+0.106, +0.143], recall 0.626 against 0.534, +0.092 [+0.068, +0.114], at the same tag count; `caption-wd-tagger` is retired and `noun-tags` writes `content_tags`' tag arm off the stored vector (2026-10-17)

todo/143. § 14gv ranked the noun head over wd by pair AUC, 0.825 against
0.726. A tag is a yes/no claim, though, so the yardstick here is precision and
recall at a cut. `probes/noun_tags.py`.

## What ran

* **Deck:** the owner's judged content chips (`content_chips.judged`). Each
  chip's noun is in both the card's dealt vocabulary and the head's 2,000.
  That is 5,729 chips on 717 images, 2,821 of them present.
* **wd:** `c["wd"][noun] >= 0.35`, read off the card, which is the shipped cut.
* **Head:** `STORE/nouns/v1.npz`'s P(yes) head on the stored SigLIP2 vector.
  It is a logit, so the cut applies to its sigmoid.
* **Intervals:** a bootstrap by image, 1,000 resamples, seed 143.
* **Bias:** the deck is not a uniform draw. `deal` takes its `WD_HI` chips
  from wd's own calls above 0.35, so wd's positives are over-sampled and its
  recall here is its best case.

| scorer | precision [95%] | recall [95%] | tags | d precision vs wd | d recall vs wd |
|---|---|---|---|---|---|
| wd-tagger >= 0.35 | 0.753 [0.733, 0.773] | 0.534 [0.517, 0.551] | 1,999 | | |
| head >= 0.15 | 0.779 [0.763, 0.794] | 0.827 [0.812, 0.842] | 2,997 | +0.025 [+0.007, +0.044] | +0.294 [+0.273, +0.314] |
| head >= 0.25 | 0.848 [0.833, 0.863] | 0.709 [0.688, 0.727] | 2,360 | +0.095 [+0.075, +0.114] | +0.175 [+0.153, +0.197] |
| **head >= 0.35** | **0.877 [0.863, 0.893]** | **0.626 [0.605, 0.645]** | **2,013** | **+0.124 [+0.106, +0.143]** | **+0.092 [+0.068, +0.114]** |
| head >= 0.45 | 0.900 [0.883, 0.914] | 0.556 [0.535, 0.575] | 1,744 | +0.146 [+0.128, +0.166] | +0.022 [-0.000, +0.045] |
| head >= 0.50 | 0.908 [0.892, 0.922] | 0.526 [0.505, 0.546] | 1,636 | +0.154 [+0.135, +0.173] | -0.007 [-0.031, +0.015] |

The full grid, 0.05 to 0.95, is the probe's output.

## Result

* **Yardstick 1 passes on a band, not at one point.** Every cut from 0.15
  to 0.40 has the lower bounds of both differences above zero. At 0.45 the
  recall interval touches zero, and from 0.50 up the head is not better on
  recall.
* **Why 0.35 within the band.** It writes as many tags as wd does on the same
  chips (2,013 against 1,999). So `content_tags` keeps the density its
  readers (browse `tag=` / `obj=`, the dash) were built against, and the
  gain is in which tags are written, not in how many. Its recall lower bound,
  +0.068, sits well clear of zero against a deck that favours wd.
* **Corpus-wide** it is 12.1 tags a row.

## What changed

* **`noun-tags`** is a `vec` stage (`nouns.tag_run`, pending
  `embedded_at IS NOT NULL AND nountag_at IS NULL`, revision 0021).
  * It writes `image_tags` rows with source `nouns:v1`.
  * It reads the vector the store already holds, so the vector read is its
    whole cost.
* **`caption-wd-tagger` left `pipeline.STAGES`.** That is 3.39M pending rows
  and ~16 h of card not spent.
  * The stored wd lists and their `image_tags` rows stay. The scene head's
    weak labels (§ 14fg), `verify`'s population and `browse_label`'s
    tag-count queries read them as they are.
  * `pad caption wd-tagger --limit n` still writes a sample.
  * The tagger's `pg.PENDING` entry and its partial index are kept, as
    florence2's were.
* **`artist-focus` no longer waits on `cap_wd_at`.** The clause was an
  ordering left over from `attrs`, and with no tagger running it would have
  stranded every untagged row.
  * Its gated pending set goes from 1.88M to 5.75M. This is not new work: it
    is the rows that were queued behind the tagger.
  * At ~1,500 rows/min that is ~64 h of the LLM lane, ordered below
    `caption-qwen3-vl`.

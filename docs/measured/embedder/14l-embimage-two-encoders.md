# § 14l. `emb_image` is two encoders, not one (2026-09-05)


Found while collecting entry 11's per-source breakdown, by the § 5 habit of
asking where an input came from: a fresh CPU embedding of an image does not
reproduce that image's *stored* vector. On a 200-image hash sample, **75 of 200
(37.5%) disagree**, median cosine over the sample 1.0000 and minimum **0.7955**
- a bimodal split, not drift.

**The cause is `embed._open`.** It upscales a sprite nearest-neighbour before
the processor sees it, because handing a 16x16 sprite to a 384px encoder is a
24x bicubic upsample that turns every hard edge into a gradient. Rows embedded
*before* that existed hold vectors from the blurred path, and `embed.run_images`
is pending-by-`id NOT IN (SELECT image_id FROM emb_image)`, so a row with a
vector is done forever however it was made. Confirmed exactly rather than
inferred: re-embedding six disagreeing rows through the raw processor with no
upscale reproduces the stored vector at **1.0000** on all six.

**What it costs, measured on the store with no card at all.** Take pairs with
equal `pix_sha` - provably the same pixels - and read their stored cosine, which
must be 1.0 for any two vectors made the same way:

| stored cos | identical-pixel pairs |
|---|---|
| >= 0.999 | 3,600 (90.0%) |
| 0.99 - 0.999 | 0 |
| 0.90 - 0.99 | 71 (1.8%) |
| < 0.90 | 329 (8.2%) |

p05 **0.8874**, min **0.7349**, and nothing in between - the gap between the
modes is the two preprocessings. So **10% of exact copies are not recognisable
as copies in this space**, and they sit *below* § 13's duplicate p50 of 0.98980
and below the recolours: a cross-era copy looks less like itself than a
palette swap does. Every stage that judges by a dot product against
`emb_image` - `dupes`, `notpix`, `outliers`, `groups.sheetness`, `align`,
`neighbours`, `pad search`, and the fine-tune's own pairs - has been reading a
mixture, and the affected third is not a random third: it is whatever was
cleaned first.

**Which vectors are wrong is not readable from the database.** There is no
embed timestamp, and the only test for a row is to embed it again, so the fix
is a corpus re-embed rather than a repair of the affected set. The clean-file
mtimes bound it - every disagreeing row in the sample was cleaned before
2026-08-28 11:20 and every agreeing one after 2026-08-26 11:02 - which is a
diagnosis, not a predicate to run a pass on.

**What is *not* affected, checked the same way.** `emb_naflex` holds 845,414
vectors and **4,000 of 4,000** identical-pixel pairs sit at cos 1.0000 in it -
one encoder, no mixture, because that table was built after the upscale
existed. So the re-embed is `emb_image` alone. `emb_pixel` is not a table:
its image tower is frozen and reproduces `emb_image` exactly (checked here at
cos 1.0000 on three rows), which is why `align` reads the fine-tuned *text*
tower against `emb_image` and works at all. And the
entry-1 fine-tune trained the text tower against these image vectors, so its
measured gains are gains *against a mixture* - the AUCs in § 14m are floors.

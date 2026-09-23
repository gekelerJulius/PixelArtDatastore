# § 13b. What a recolour is worth, and what it costs to keep (2026-09-03)


§ 13 established that copies and recolours can be decided exactly. This is what
follows from it, measured over the 193,000 rows signed at the time:

| relation | families | images | redundant |
|---|---|---|---|
| identical pixels (`copy`) | 481 | 2,050 | **1,569** — 0.8% |
| same drawing (`copy` or `recolour`) | 5,219 | 56,486 | **51,267** — 26.6% |

**Retiring copies is not worth a mechanism.** 0.8% of the surviving corpus,
because `pad dupes --apply` already took them - along with roughly twice as
many recolours. The 26.6% is the whole prize, and the mechanism that handles
it handles copies for free.

**The saving is per stage, not per image.** A recolour changes exactly one
thing, and the stages divide on whether they depend on it:

| stage | shareable | why |
|---|---|---|
| `attrs` facets in `variants.SHARED` | yes | style, medium, perspective, objects, characters, items, scenery: a palette changes none of them |
| `attrs` time_of_day / mood / setting | no | a palette is exactly what changes them - a blue recolour reads as night |
| `caption-*` | no | "a red flower" / "a blue flower" |
| `embed-*` | never | colour-sensitive, and the pair is entry 1's best positive |
| `clean`, `stats`, `align`, `notpix` | no, and cheap | per-file, milliseconds |

`attrs` is 8.4s a call and 68 days for its 693,498 pending rows, so running it
once per family is the single largest lever on it found so far - larger than
either half of entry 8, and composable with them. At 26.6% that is ~18 days.

**Facets are inherited through a view, never copied into the member's row.**
The alternative writes the rep's answer into every member, which makes "attrs
computed this" and "a sibling did" indistinguishable: a re-run cannot be
targeted, and a family that later splits keeps wrong values with nothing to
find them by. `image_facets` resolves at read time, `images.style` keeps its
old meaning, and `image_tags` - the surface downstream already reads - is
rebuilt on top so an inherited style is findable. `inherited` is a column on
the view, so nothing has to guess.

**Colour is already a first-class column,** which is why dropping the merged
caption for a member costs less than it looks: `palette`, `true_palette` and
`n_colors` are exact and per image, so a generator conditioned on facets plus
palette loses nothing a VLM would have told it about colour.

**A recolour family is a free segmentation.** Colours that change as a set
across the family are a part; the ones that never change are the outline and
background. `variants.parts()` returns that partition - exact, no annotation,
no model - and it is derived on demand rather than stored, being one pass over
files already on disk.

### One thing that had to be guarded

A single flat colour canonicalises to a *constant* index image, so every 64x64
flat tile hashed alike and 79 unrelated ones came out as one recolour family.
True by the definition (a red square is a recolour of a blue one) and useless.
0.58% of the corpus, nearly all opengameart tiles that `clean` reduced to one
colour. Guarded in `signature` for new rows and in `group` on the stored
colour count for rows already signed.

### Checked, and clean

The recolour families do **not** contaminate the embedder benchmark:
`pixelgpt`, which `pad bench embed` scores leave-one-out retrieval over, has
**zero** within-set families, so entry 1's decision stands. The hand-labelled
set has 3 families over 7 of its 362 signed images (~2%) - small, and worth
knowing for entry 14 rather than acting on.

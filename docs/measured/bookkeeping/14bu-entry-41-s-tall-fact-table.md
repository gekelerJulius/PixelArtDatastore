# § 14bu. Entry 41's tall fact table is 20.3M rows, 0.5 GB and one minute of insert (2026-09-09)


The entry proposes `image_facts` for the four shapes "what is true about this
image" lives in, and its scariest input had never been priced: wd-tagger's tags
are a comma list on 1.03M `captions` rows, so "the tag table falls out for free
as `attr='tag'`" is a claim about tens of millions of rows.
`probes/facts_sizing.py` puts 20,000 images through the entry's own DDL in a
scratch file and weighs the result.

| source | rows / 20k images | corpus-wide |
|---|---|---|
| wd-tagger (`attr='tag'`) | 279,606 | 16.5M |
| `stats.dither` / `aa` / `notpix` | 53,839 | 3.1M |
| siglip2 (`image_probes`) | 10,523 | 0.6M |
| `attrs` columns | 600 | 0.04M |
| human (`attributes`) | 55 | 0.003M |

**20.3M rows, 0.5 GB, and the insert alone is one minute** - against a 31 GB
store, so the storage objection to the tall form does not survive being
measured. Every read the new shape has to serve takes an index on
`(attr, value, image_id)` or the primary key, checked with `EXPLAIN QUERY PLAN`
before any DDL runs on the store (§ 13c is what skipping that costs): one
image's facts is a primary-key search, a stage's pending predicate and a single
tag's images are covering-index searches, and the **tag histogram `image_tags`
cannot express at all today is 2 ms over 279,606 tag rows**.

**The sampling constant matters and that is a finding in itself.** Drawn with
`(id * 2654435761) % 1000003` - the permutation `/label`, `/pairs` and `/cuts`
all draw from - a 1.7% sample carried **1,667 of the corpus's 2,564 human
answers**, because the labelled images *are* the small-hash head of that
permutation. Any probe sampling this corpus for something the decks have
touched needs a different constant, or it prices the labelled fraction 40x too
high.

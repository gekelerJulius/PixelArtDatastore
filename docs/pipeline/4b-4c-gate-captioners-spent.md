# 4b, 4c and `GATE` — what the captioners are not spent on


The owner's rule (2026-09-15): the scrapers take everything, and the card is
spent only on what is probably good pixel art. Every stage below the
captioners reads a caption, so `pipeline.GATE` sits on the two captioners and
holds an image back from all of them until three checks have run and passed:

* **medium** says P(pixel art) >= `medium.GATE` (0.05), or a person said pixel
  art. Out of fold on 6,663 answers 0.05 flags 965, 2.3% of them pixel art,
  and catches 65% of the rest; held out whole, r/PixelArt 5.0%. That is why it
  is a skip: `pad medium --gate-deck` deals uniform `:gate` cards over what it
  holds back, and `pad medium --retire-gate --apply` retires only once they
  bound the not-pixel-art share at `suspects.BAR`.
* **suspects** (4c) put it in the latest round's train tier, or a person kept
  it, or it could not be scored. `suspects.tiers` writes the tier of each
  arrival; `next_round` rewrites every image's, which is what moves an image
  across the gate. An arrival has no `emb_iso` - that pass is manual and
  corpus-wide - so `suspects._iso` computes it against the corpus vectors,
  read once per process. An arrival newer than that read is scored as a
  query against them: until 2026-10-05 it was skipped instead, and "could
  not be scored" let 3.78M rows through (docs/measured/bookkeeping.md
  § 14hf, TODO entry 120). `unscored` above 1% of live is that bug again.
* **arrival** (4b) has looked, and it is not a suspected duplicate. A proved
  copy is retired as `dedupe` does; a phash neighbour at cosine >= `VETO` with
  an older keeper gets a `dupe_edges` row, and `last()` then holds it back. A
  `/pairs` answer of `frame` or `different` releases it. Rows that existed
  before this stage carry `baseline`.

Nothing here is a retirement except the proved copy, and nothing strands: each
check is a row a stage writes, and the gate is SQL over those rows, so a new
round or a person's answer re-pends an image with no bookkeeping. Within the
captioners and `attrs`, work is ordered by P(pixel art), highest first.

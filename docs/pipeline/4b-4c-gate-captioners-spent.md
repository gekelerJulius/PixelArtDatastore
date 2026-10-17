# 4b, 4c and `GATE` — what the captioners are not spent on


The owner's rule (2026-09-15): the scrapers take everything, and the card is
spent only on what is probably good pixel art. Every stage below the
captioners reads a caption, so `pipeline.GATE` sits on the two captioners and
holds an image back from all of them until its checks have run and passed.
There were three until 2026-10-07; **suspects is no longer one of them**:

* **medium** says P(pixel art) >= `medium.GATE` (0.05), or a person said pixel
  art. Out of fold on 6,663 answers 0.05 flags 965, 2.3% of them pixel art,
  and catches 65% of the rest; held out whole, r/PixelArt 5.0%. That is why it
  is a skip: `pad medium --gate-deck` deals uniform `:gate` cards over what it
  holds back, and `pad medium --retire-gate --apply` retires only once they
  bound the not-pixel-art share at `suspects.BAR`.
* **suspects** (4c), until 2026-10-07, put it in the latest round's train
  tier, or a person kept it, or it could not be scored. It left the gate
  because v38 (fit 2026-09-17 on 2.16M rows) called 79% of a 7.87M-row corpus
  "not certified" - 78% of pixeljoint - and 4.1M live rows sat uncaptioned
  beside an idle card, every one already left live by `reject` (6b), which
  is the stage that retires what a person would throw away. **The stage
  itself was retired on 2026-10-09** (owner; docs/measured/throughput.md
  § 14hp, todo/done/136): it is out of `pipeline.STAGES` and `pg.PENDING`,
  nothing writes `tier`, `tier_at` or an arrival's `emb_iso`, and
  `suspects.tiers`, `next_round` and `_iso` are deleted. `images.tier` is
  what v38 last said about the rows that existed then (860,457 live rows
  have none on 2026-10-13), and the suspects / holdout / rejectlike decks
  serve the cards already dealt. A train set is a cut on `reject_p`
  (TODO entry 50).
* **arrival** (4b) has looked, and it is not a suspected duplicate. A proved
  copy is retired as `dedupe` does; a phash neighbour at cosine >= `VETO` with
  an older keeper gets a `dupe_edges` row, and `last()` then holds it back. A
  `/pairs` answer of `frame` or `different` releases it. Rows that existed
  before this stage carry `baseline`.

Nothing here is a retirement except the proved copy, and nothing strands: each
check is a row a stage writes, and the gate is SQL over those rows, so a new
round or a person's answer re-pends an image with no bookkeeping. Within the
two LLM stages, work is ordered likeliest scene first (`pipeline.BY_SCENE`);
until they were retired, florence2 and the tagger went by P(pixel art).

## 111. Does `pad search` read better through `emb_pixel_nouns`'s text tower?

* **Status quo** - `embed.search` on `emb_image` turns the query into a
  vector with stock SigLIP2's text tower (`pad/embed.py` `search`). The text
  tower from entry 110 (`pixel_nouns`) has an image tower identical to
  SigLIP2's, so it can be swapped in against the stored vectors with no
  re-embed. It scores nouns on the deck at 0.854 against SigLIP2's 0.630
  (§ 14gf). But it was trained only on "pixel art of a {noun}", and a
  search query is free text. Caption AUC holding at 0.995 suggests general
  text survived. That is a guess, not a measurement.
* **Improvement** - swap the tower `search` uses for `emb_image` (one line,
  in `search`'s model-name pick), if it reads free text at least as well.
  **Yardstick:** caption->image retrieval on `finetune.HELD_OUT` rows, which
  `content_rows` keeps out of every fine-tune. Take 5,000 such rows with a
  merged caption, rank each caption's own image among the 5,000 stored
  `emb_image` vectors, and compare recall@1/@10 and MRR for siglip2, `pixel`
  and `pixel_nouns`, with a paired bootstrap over rows. Run it twice: on
  whole captions (long free text), and on the caption's first noun phrase
  (a typed query). Adopt if `pixel_nouns` - siglip2 has a lower bound >= 0
  on both. A tie within +-0.01 recall@10 is also an adopt, because the noun
  gain is the reason to swap.
* **Code ready** - no. `embed.query_text(strings, name)` is the encoder and
  `dupes.topk_sim` is not needed at 5k. About 40 lines in
  `probes/content_distill.py` as a `search` subcommand.
* **Time** - ~1h of work. The text tower runs on CPU (`taskset -c 8-19
  PAD_DEVICE=cpu`): 15,000 encodes across three towers, in minutes. No card.

Free-text search exists only in `pad search` (cli.py). The browser's search
box is a caption LIKE, so the user-visible payoff of a pass here is a
semantic search box in browse. That is a separate change, not part of this
entry.

**2026-10-02, gate passed (§ 14gh).** On 1,381 held rows, recall@10 over
siglip2 is +0.045 [+0.032, +0.059] on whole captions and +0.026 [+0.014,
+0.038] on a typed noun phrase. Left: the one-line swap in `embed.search`,
which is the owner's call (it deploys `emb_pixel_nouns`).

**2026-10-03 - swapped, on the owner's call.** `embed.search` on `emb_image`
now encodes the query with `pixel_nouns`' text tower. Every other
`query_text` caller (align, verify, notpix, medium, groups) keeps siglip2,
because its cuts and prompts were fit on that tower.

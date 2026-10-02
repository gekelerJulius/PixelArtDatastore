## 113. Content tags for nouns outside the 2,000, from `pixel_nouns`

* **Status quo** - content tags exist for the 2,000 nouns of entry 101's
  vocabulary and nothing else. A noun that is not in that vocabulary, such
  as the typed ones (ogre, milkshake, corpse), cannot be asked of the corpus
  except through `pad search`. `pixel_nouns` reads never-trained nouns at
  0.804 on the deck, against 0.546 for `pixel` (§ 14gf). That figure covers
  56 test nouns on 340 images, which says nothing about precision at the top
  of a 7.9M ranking, the place a tag is actually used.
* **Improvement** - one text vector per new noun, scored against every
  stored `emb_image` vector through `dupes.topk_sim`. A noun costs one text
  forward plus one streamed matmul, which is seconds. A tag written past a
  calibrated cut makes any noun a content tag, with no head to fit.
  **Yardstick (kill-gate, on a sample):**
  1. Mine 50 nouns from merged captions that are outside
     `probes/content_vocab.json`, stratified by caption frequency.
  2. For each, take the top 50 of the live corpus under `pixel_nouns` and
     under `pixel`, and a random 50 from ranks 1k-10k.
  3. Ask qwen3-vl the same yes/no as `content_distill.ask`.
  4. Read precision@50 per tower, bootstrapped over nouns.

  Book the corpus pass if `pixel_nouns`' precision@50 is >= 0.80 with a
  lower bound above `pixel`'s point. The deep-rank sample says where a cut
  could sit, which is entry 108's calibration question.
* **Code ready** - partial. `embed.query_text`, `dupes.vectors` /
  `topk_sim` and `content_distill.ask` all exist. Missing: the noun miner and
  the sampling, about 80 lines in `content_distill.py`.
* **Time** - ~2h of work. Plus about 50 nouns x 150 asks = 7,500 qwen3-vl
  asks, which is ~40 min at caption rate. It goes through llama-swap's
  `qwen3-vl` entry, so it shares that entry's concurrency with the pipeline,
  or runs in a stopped-pipeline window. Each `topk_sim` over 7.9M is a
  CPU-able stream.

Upstream of the corpus pass: whether a tag is a stored `image_facts` row
(`probe:pixel_nouns`) or computed on query. If the vocabulary is open, the
store is the wrong place for most nouns, and this becomes 111's search with a
threshold. The gate's answer decides.

**Gate passed 2026-10-02 (docs/measured/embedder.md § 14gm).** precision@50
0.848 [0.800, 0.890] under `pixel_nouns` against 0.726 under `pixel`, over
50 mined nouns on all 7.86M live vectors; 6,817 asks took 12 minutes, not 40.
The upstream question is answered too: ranks 1k-10k are still 0.465 yes and
the crossing differs per noun, so a stored tag would need a per-noun cut
paid in asks, and the cheap shape is the query - 111's search with a top-k.
Left: that wiring, behind the owner's call on 111; and an owner's read of one
noun's top 50 to bound how much of +0.122 is the judge being the teacher.

**2026-10-03 - closed with 111's swap.** The tag for a noun outside the 2,000
is `pad search "pixel art of a <noun>"` with a top-k, which now goes through
`pixel_nouns`. No stored `probe:pixel_nouns` facts. The owner's read of one
noun's top 50, to bound how much of +0.122 is the judge being the teacher, was
not done.

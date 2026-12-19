# § 14gh. `emb_pixel_nouns`'s text tower finds held-out images from free text better than stock SigLIP2's: recall@10 +0.045 [+0.032, +0.059] on whole captions and +0.026 [+0.014, +0.038] on a typed noun phrase (2026-10-02)

Entry 111 asked whether `pad search`, which encodes a query with stock
SigLIP2's text tower against `emb_image`, should switch to entry 110's
noun-tuned text tower. That tower was trained only on "pixel art of a
{noun}" (§ 14gf), so free text was the open risk.

**Setup** (`probes/content_distill.py search`, CPU):
- **Rows:** `finetune.HELD_OUT` rows with a merged caption, in md5 order.
  No fine-tune trained on them. On 2026-10-02 there were 1,436 of them, and
  1,381 of those have a content noun phrase.
- **Task:** each query ranks its own image among the 1,381 stored
  `emb_image` vectors.
- **Two query kinds:**
  - the whole merged caption, which is long free text truncated at 64
    tokens;
  - its first noun phrase whose head is in the content vocabulary ("lava
    rock"). This stands in for a typed query. The first chunk outright is
    mostly the captioner's opener ("A pixelated depiction").
- **Intervals:** paired bootstraps over rows, each tower against siglip2.

```
                 r@1     r@10    MRR     d r@1                  d r@10                 d MRR
whole caption
  siglip2        0.651   0.908   0.748
  pixel          0.692   0.928   0.782   +0.041 [+0.022, +0.059]  +0.020 [+0.009, +0.030]  +0.034 [+0.023, +0.045]
  pixel_nouns    0.717   0.953   0.806   +0.066 [+0.048, +0.086]  +0.045 [+0.032, +0.059]  +0.058 [+0.046, +0.071]
first noun phrase
  siglip2        0.300   0.649   0.418
  pixel          0.322   0.660   0.438   +0.022 [+0.006, +0.036]  +0.012 [+0.001, +0.022]  +0.020 [+0.010, +0.029]
  pixel_nouns    0.316   0.675   0.440   +0.016 [-0.001, +0.032]  +0.026 [+0.014, +0.038]  +0.022 [+0.011, +0.031]
```

**Reading.** `pixel_nouns` passes entry 111's gate: its recall@10 lower
bound is above zero on both query kinds. It is also the best tower on every
line except recall@1 on phrases, where it ties `pixel`. Training on nouns
alone did not cost free text. It gained on it, most on long captions.

The swap is the `name` pick in `embed.search`, with no re-embed. It is
not made here, because deploying `emb_pixel_nouns` is the owner's call. The
browser's search box is a caption LIKE and does not read this path.

**Deployed, 2026-10-03.** The owner made the call and `embed.search` encodes
`emb_image` queries with `pixel_nouns` (77c154b). The browser's box now reads
this path too: `/images` searches the picture by default, and the old LIKE is
behind its "caption & title text" switch (`match=text`). The LIKE found
"robot" in 153,571 captions, many of which only mention a robot in passing.
Through `embed.search`, every captioned image in the top 60 says robot: 30/30
for "robot" and 32/32 for "pixel art of a robot". About half of the top 60
had no caption to check. `embed.search` also returns live images only now.
1,650 of the nearest 2,000 to "robot" were retired rows that keep their
vectors. Filtering them in an HNSW iterative scan (`relaxed_order`,
pgvector 0.8.6) takes 0.8-3.3s for 2,000 live rows on a warm connection. On
the CPU the browse process pays about 13s once to load the model
(`restart-browse.sh` runs it on `PAD_DEVICE=cpu`, off the pipeline's card).

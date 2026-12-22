# § 14gq. The captioners and SigLIP2 do fail on the same chips: `merged` against the noun head is OR 4.5 [3.9, 5.3], 2.6 [2.2, 3.1] on named chips; a caption-blind zero-shot reading still shows 1.6 [1.4, 1.9] against its own ceiling of 2.3; qwen3-vl is the one captioner whose named-chip errors the head does not share (0.69 [0.56, 0.86]); nothing concentrates on small sprites (2026-10-03)

Entry 102 asked whether the captioners and the image vector make independent
mistakes. Every agreement signal here assumes they do: `align.cos`, the
neighbour vote, entry 5's ensemble, and entry 101's agreement weights. This
was read on entry 101's chip deck, which holds 4,379 judged chips on 551
images, half of them present. `probes/cofail.py` does it on the CPU with no new
asks.

**Method.** For each chip, every witness is either right or wrong about
whether the noun is present. A captioner says present when its caption names
the noun. A captioner is scored only on the images it captioned. SigLIP2 is
read two ways, because neither reading is clean:

* `head` is content_heads' `plain` arm. It scores 0.80 on pair AUC, but it
  was fit to `merged`'s nouns, so some of its shared error is the head
  copying its label.
* `zeroshot` is the cosine to "pixel art of a <noun>". It never saw a
  caption, but its pair AUC is only about 0.6.

Both readings are cut where their yes-rate equals the deck's present rate.
The head's own cut, logit 0, says present on 13% of chips, so nearly all of
its errors become misses that `merged` also makes. Under that cut the head's
pooled OR is 17.0, and that number is an artefact of the cut.

The table reports the odds ratio of (captioner wrong, SigLIP2 wrong) over
chips, with a 2,000-draw bootstrap over images. OR = 1 means the two fail
independently.

```
                         V wrong  S wrong  P(S wrong|V wrong)     OR
merged x head    all      0.325    0.209   0.388 [0.363, 0.413]   4.51 [3.92, 5.29]
                 named    0.424    0.255   0.358 [0.333, 0.384]   2.58 [2.19, 3.07]
                 decoys   0.088    0.101   0.728 [0.646, 0.808]  61.95 [37.95, 110.71]
florence2 x head named    0.405    0.255   0.378 [0.350, 0.406]   2.95 [2.51, 3.50]
qwen3-vl x head  named    0.583    0.248   0.218 [0.196, 0.241]   0.69 [0.56, 0.86]
merged x zeroshot all     0.325    0.388   0.465 [0.434, 0.496]   1.61 [1.37, 1.89]
                 named    0.424    0.418   0.458 [0.427, 0.490]   1.33 [1.14, 1.56]
florence2 x zs   named    0.405    0.418   0.416 [0.387, 0.444]   0.98 [0.85, 1.12]
qwen3-vl x zs    named    0.583    0.404   0.401 [0.369, 0.436]   0.97 [0.78, 1.21]
ceiling: head x zeroshot (same vector)                            2.29 [1.98, 2.66]
```

* **They fail together.** Where `merged` is wrong, the head is wrong 0.388
  of the time, against 0.209 overall, which is 1.9x. The decoys carry most
  of that. A decoy is a noun no source named, and the owner still marked 8.8%
  of them present. Neither witness can name content that nothing upstream
  put into words, so those misses are shared by construction of the deck as
  much as by the images. On the named chips, where both witnesses had a real
  chance, the OR is 2.6 [2.2, 3.1].
* **Much of that is not the head copying its label.** The zero-shot
  reading never saw a caption, and against `merged` it still reads 1.61
  [1.37, 1.89]. The zero-shot probe is weak, so its OR cannot go much above
  1 whatever the truth is. The ceiling row measures how far it can go:
  against the head built on the *same* vector, zero-shot reaches only 2.29.
  On a log scale, 1.61 is 0.57 of that ceiling. So the independent reading
  sees more than half of the shared failure it is able to see at all. On
  named chips alone it is 1.33 [1.14, 1.56], and florence2 and qwen3-vl taken
  separately are 0.98 and 0.97 there, both within ±0.15 of independence.
  The shared part is therefore real, but it mostly lives in content that
  nobody names.
* **qwen3-vl is the complementary witness.** On named chips it is wrong
  0.583 of the time, mostly by missing nouns, because its captions are short.
  Its errors are anti-correlated with the head's (0.69 [0.56, 0.86]).
  florence2 and `merged` behave like the head's label (2.95, 2.58). This is
  consistent with § 14gg, where qwen3-vl's yes/no *plus* the head was the
  combination that added +0.032.
* **Small sprites are not the shared failure.** For `merged` x head, the OR
  is 3.61 [1.79, 6.84] at ≤32px native and 4.66 [3.91, 5.59] above 128px.
  Zero-shot at ≤64px is below 1 (0.66 and 0.55). The size strata hold 22 and
  60 images, so the size claim rests on wide intervals. By source, `merged`
  x head stays between 3.3 and 6.9, and no source stands out once its
  interval is read.

**What changes.** A captioner and the noun head agreeing is not two
independent confirmations. That holds most strongly for `merged` and
florence2, whose nouns are what the head was trained on. Entry 101's
agreement-weight arm trailed `plain` at every read (0.786 against 0.811 at the first). This
section explains why: the witnesses it counted as agreement are partly the
same witness. The image vector belongs in the ensemble as one member whose
weight is fit on the owner's chips, not as a referee. Among the captioners,
qwen3-vl is the one to pair it with. The entry's "down-weight agreement in
the small strata" branch does not apply, because the shared failure sits in
unnamed content at every size, not in small sprites.

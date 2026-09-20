# § 14eg. SigLIP2 cos(image, its own caption) is *below chance* as a bad-caption gate: AUC 0.378 (2026-09-20)


The routing idea was: caption with the fast model, then spend a slow second
opinion only on the least-similar image/caption pairs. It does not work, and it
fails in the direction that costs you the budget.

`probes/caption_cos_gate.py`, the 400-image `opus` labelled draw, stored corpus
captions, SigLIP2's own text tower (`embed.query_text`, 64 tokens - note
`emb_text` is Qwen3-Embedding at 1024d and is **not** in `emb_image`'s space, so
this is a forward pass and not a join):

```
n=381   stored-caption subj@12 0.711   cos 0.172 +- 0.058
AUC(cos ranks a right caption above a wrong one)   0.378
worst 10%:  3 of 39 wrong   (0.08 vs 0.29 base)   catches  3% of all wrong
worst 20%: 10 of 78 wrong   (0.13 vs 0.29 base)   catches  9% of all wrong
worst 30%: 16 of 115 wrong  (0.14 vs 0.29 base)   catches 15% of all wrong
```

0.378 is not "no signal", it is inverted: the lowest-cosine decile is **less**
than a third as likely to be wrong as the corpus base rate, so routing the
bottom 10% to a 6x-slower model spends the whole budget on the captions that
were already right. The plausible mechanism is length and specificity - a
generic "pixel art sprite on a transparent background" sits high against almost
any sprite, and those are exactly the vague captions `subject_hit` scores as
misses, while a correct and specific noun phrase is one of 64 tokens against a
pooled vector and scores lower.

This does not contradict the right-vs-wrong **0.978** AUC quoted for SigLIP2
(TODO 78): that number is a caption swapped in from a *different image*, which
is a different and much easier question. A caption that is merely vague is not
a caption of something else.

Also on the same draw: the stored merged captions score **0.711** subj@12 where
a single-shot `qwen3-vl` scores 0.445 (§ 14dv). The merge is worth 0.27 of
subject accuracy and a single-model probe is not a measurement of what the
corpus holds.

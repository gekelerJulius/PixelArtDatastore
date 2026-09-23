# § 2h. Neither align nor agreement can arbitrate; the fixed order wins (2026-09-02)


Entry 3 wanted `align` to pick the winning source and the LLM to do nothing but
phrase it — "trust becomes evidence rather than a hunch". Tested on the 809
hand-labelled subjects, that is backwards.

| how the caption is chosen | subject named |
|---|---|
| **`attrs.rank()`'s fixed order** | **0.397** |
| the caption the others most corroborate | 0.320 |
| the source with the highest `align.cos` | 0.290 |

`align` scores only florence2 and wd-tagger on every row, so the head-to-head is
between those two, and it is decisive: picking the higher `align.cos` of the
pair scores 0.273 against 0.299 for always taking florence2 — **−0.026, CI
[−0.042, −0.009]**. It prefers wd-tagger on 24% of images and loses by it.

Not a contradiction of § 1, which found `align.cos` monotone across bands: it is
a good *absolute* filter and a poor *comparator*. Ranking two captions of the
same image is the fine-grained question, and that is where SigLIP2 reads
AUC 0.68–0.76.

Agreement (§ 2e) fails as a selector for a different reason: it picks the
caption that echoes the majority, and the majority here is three weak
captioners against one good one. It says whether to trust a caption, not which
to take — those are different questions and the same number answers only the
first.

**What survives:** the fixed order, which is now itself measured per size band
(§ 2d). Entry 3's second half — that the merge does not need a 35B model to
phrase a decision already made — is untouched by this and still open.

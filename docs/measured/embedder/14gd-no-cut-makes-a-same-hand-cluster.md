## 14gd. No cosine cut makes a "same hand" cluster: 98% precision keeps 0.7% of an artist's pairs together

`probes/author_cluster.py`, entry 109 part 8, 2026-10-02, CPU. The plan was an
anonymous cluster for the rows with no author - a connected component of
images linked at cosine >= cut, in the author space of § 14ga - as a split and
sampling key. The kill-gate is read on pixeljoint's named rows, a site neither
head was fit on, which is the condition the unknown rows are in: 16,830 images
of 2,104 artists, <= 10 each, one per group, about 63,400 same-artist pairs.

| space | cut | precision of co-clustered pairs | recall | largest |
|---|---|---|---|---|
| SigLIP2 | 0.90 | 0.009 | 0.034 | 669 |
| SigLIP2 | 0.95 | 0.842 [0.813, 0.869] | 0.0090 | 10 |
| SigLIP2 | 0.97 | 0.979 [0.955, 0.992] | 0.0045 | 6 |
| pixilart head | 0.97 | 0.349 [0.334, 0.364] | 0.0218 | 41 |
| pixilart head | 0.98 | 0.859 [0.833, 0.883] | 0.0106 | 10 |
| reddit head | 0.95 | 0.663 [0.640, 0.686] | 0.0176 | 21 |
| reddit head | 0.97 | **0.978 [0.960, 0.989]** | **0.0071** | 7 |

(Intervals are over pairs, which share images, so they are narrower than the
truth.) There is no middle: one step looser than a precise cut and the
components chain into one cluster of thousands at precision under 1%. The best
precise point keeps **447 of ~63,400 same-artist pairs together, 0.7%**, and
what it links is what `variants` and `dupe_edges` already hold - near copies.
A cluster key that leaves 99% of a hand's pairs free to straddle train and
eval does not do the job it was for, so `author_cluster` is not written. The
unknown rows (about 35,000 outside pixeljoint) stay keyed by their sheet and
copy components (§ 14fy).

This agrees with § 14ga from the other side: the head is +0.008 mAP@10 across
sites, and a retrieval gain that small is not a partition.

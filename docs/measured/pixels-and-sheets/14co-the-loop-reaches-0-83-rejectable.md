# § 14co. The loop reaches 0.83% of the rejectable corpus, and retiring deletes the way out (2026-09-12)


Taken after v9 retired 3,642 images, across every answer given to entry 43's
fourteen rounds. `probes/suspects_instrument.py` prints all four blocks.

Base rate, pooled over every round's 20-card uniform stratum: **101/280 =
0.3607 [0.3044, 0.4200]**, so **427,562-589,873 rejectable** of 1,404,498 live.
The five certified rules' remaining eligible set is **4,212 = 0.83%** of the
point estimate. "Remaining", not lifetime recall: those fire sets already had
their rejects harvested, and v10's frozen `fires` of 5,000 is 504 live today.

**1. The threshold is a size, not a score.** `next_round` sets
`t = s[order[TOP_FIRE - 1]]`, so a rule fires on exactly its top 5,000 whatever
its precision does. Precision by rank decade, pooled across rounds as `tally`
pools it:

| rank from | cards | precision | [exact 95%] |
|---|---|---|---|
| 0 | 200/200 | 1.000 | [0.9817, 1] |
| 1,000 | 208/208 | 1.000 | [0.9824, 1] |
| 3,000 | 229/229 | 1.000 | [0.9840, 1] |
| 10,000 | 240/240 | 1.000 | [0.9847, 1] |
| 30,000 | 235/240 | 0.979 | [0.9521, 0.9932] |
| 100,000 | 211/240 | 0.879 | [0.8311, 0.9176] |
| 300,000 | 72/240 | 0.300 | [0.2427, 0.3623] |

**This profile is a shape and must not be turned into an image count.** A bin's
size is a rank range in *one* round's ordering; its precision is pooled over
seven of them, and the top-30k Jaccard across v9/v10/v11 is only 0.774-0.858. So
`N_b` and `p_b` describe different populations and `sum(N_b * p_b)` bounds
nothing - the objection applies to any such conversion, not only to a cut. What
the shape does license: the 5,000 cap is far more conservative than the evidence
under it, and per-bin retirement, which `RANK_BINS` was built for, has never
been exercised.

**2. Below the top ~100k the ranking carries no detectable signal.** The bottom
bin is 0.300 [0.243, 0.362] against a base rate of 0.361 [0.304, 0.420]: the
intervals overlap heavily, so it is uninformative and **the data cannot
distinguish it from chance** - not "below chance". That bin holds 1,046,298
images, 78% of the corpus, and at base rate most of the rejectable mass with it.
The base rate itself has not moved over fourteen rounds: slope +0.0093/round
[-0.0064, +0.0251], p=0.267, which over the fourteen is [-0.09, +0.35]
absolute - a *weak* null. 3,642 retires produced no detectable change, exactly
as 0.83% predicts, and the probe cannot exclude real drift.

**3. The fit has never seen the corpus interior.** Of 5,487 labels, **90.6% are
positive**: top 1,763 (99.1%), rank bins 1,597 (87.4%), certify cohorts 1,549
(97.0%), mid 160 (98.8%), single-feature tails 138 (47.1%), and **280 unbiased
random (36.1%)**. Trained on the 4,826 biased and scored on those 280, the
22-scalar model reads **AUC 0.8719** - real signal, and the honest number.
`fit`'s own `auc_cv` of 0.975 is cross-validated on the 90.6%-positive sample
and answers a different question: how well it separates cards, not the corpus.

**4. Retiring deletes the vector and orphans the label.** `ingest.retire` calls
`embed.forget`, so 0 of v9's 3,642 rejects keep a vector. Of 5,110 labelled
cards, 4,595 are retired and vector-less, and the 488 that still have one are
**99.2% keeps** - about four positives in the whole trainable set, so an
embedding trained on this history is not a null result but an empty positive
class. The snapshot preserves `raw` and `z`, which is why `fit` still works: the
loop can refit its 22 scalars forever and can never upgrade to a richer
representation on anything already retired.

The label is cut from its file too. Snapshots and `verdicts` are keyed by
`image_id`; `rejects` is keyed by path and has no id column (its `meta` mentions
one in 53 of 648,262 rows); the snapshot holds `cos`, `near`, `p`, `raw`,
`stratum`, `z` and no locator. Only `images` joined the two and `retire` deletes
it - and `restore` calls `add()`, which assigns a **new** id, so it does not
rejoin them either. The files are all still on disk (200/200 sampled).
Rejoining therefore needs a fingerprint out of the snapshot's own `raw`, and
only the six fields `features.extract` computes from the file alone can serve.
Measured the one honest way, on the *live* cards where the truth is known:

| key | unique + correct, of 515 |
|---|---|
| `verdicts.at` against `rejects.at`, ±0.5s | 42.4% (2,636 of 4,580 orphans ambiguous; worse widening - 0.6% at ±2s) |
| `(area, n_colors)` | 82 |
| area, true_colors/n_colors, alpha_ratio, bytes_px, pixel_scale | **363 (70.5%)**, 1 wrong, 146 ambiguous, 5 no match |

So a temporal join is dead - a person retires many images a second - and the
six-field key is a *probabilistic* join needing a confirming check, not an
identity. `clean` rewrites `n_colors` after a card is drawn, so `true_colors`
matches it better (502/515 against 476/515) and both are tried.

**5. The same deletion blinded the drift check.** Live snapshots fell 1,003 ->
515, and snapshots firing today are 5 for v7 (drift-in upper bound 0.52, which
bounds nothing) and **0 for v10, v11, v12 and v13** - no bound at all. The v9
retire consumed the sample that gave `probes/suspects_drift.py` its power, and
`retire_fires` gates on `_certified` alone and never checked drift: that was a
hand-run pre-flight. Any further retire needs a sample with power first.

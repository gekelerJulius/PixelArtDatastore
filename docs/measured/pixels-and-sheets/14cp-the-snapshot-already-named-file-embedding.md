# § 14cp. The snapshot already named the file, and the embedding does not yet beat the scalars (2026-09-12)


Entry 44 done, entry 45 measured and **not** passed. `probes/suspects_embed.py`
prints the comparison; `pad suspects --recover` did the repair.

**1. § 14co was wrong about the locator, and it was the expensive half.** That
section read the card snapshot as holding "`cos`, `near`, `p`, `raw`, `stratum`
and no locator", and priced rejoining an orphaned label to its file at a
six-field fingerprint: 70.5% unique, one wrong match in 515, 13 minutes of CPU.
The snapshot holds **`path`**. `_card` has always written it and `suspects.py`'s
own module docstring says why - "The path is what lets a future head re-embed a
rejected card's file" - and `rejects` is keyed by path. `near` is the *reference*
reject's path, which is what the reading confused it with. So the join is by
name: **4,742 of 4,829 orphans resolve**, with no wrong match available to make.
The fingerprint was never needed; `refind` stays in the probe as the record of
the wrong turn, its numbers not re-derived.

The residue of the *path* join is 87 and fully explained: **64** cards whose
snapshot has no path (`_card` writes `row and row["path"]`, so an image already
retired when the card was drawn stores `None`), and **23** whose path is not in
`rejects` because `restore` brought the file back under a new id - the same
severing entry 44 names, seen from the other side.

**All 87 recovered anyway, and that is the sharper form of the finding.** The
recovery keys on `derived/<id>.png`, which `clean` names by the id the label
already carries, so it needs no path at all: 4,829 of 4,829, with the path only
ever a fallback. The label was never as far from its file as § 14co made it -
first the snapshot named the file, and underneath that the *id* did.

**2. What the repair cost and returned.** `ingest.retire` now writes the vector
to `emb_retired` immediately before `embed.forget`, and `--recover` re-embedded
the backlog: **4,829 of 4,829, nothing failed to decode**, ~80s of card. It
embeds `derived/<id>.png`, not the original - **4,829 of 4,829 took that branch
and none took the original-file fallback**, because `retire` deletes rows and
never files. This matters more than it looks: `embed.run_images` stores
`COALESCE(clean_path, path)`, so every vector in `emb_image` is of the *cleaned*
file, and a positive class embedded from originals would have differed from its
negatives by the cleaner rather than by what a person judged - a confound an AUC
cannot tell from signal. Counted rather than assumed, because assuming it is how
it would have got through.

The width is checked the same way: `emb_retired` holds one distinct
`length(embedding)`, **4608** = 1152 float32, identical to `emb_image`. A plain
BLOB column has no `FLOAT[1152]` to reject a mismatch the way a vec0 table
would, so a wrong-width or wrong-model vector would train and score without
complaint.

| labelled cards with a vector | reject | keep |
|---|---|---|
| before | 4 | 484 |
| after | 4,584 | 499 |

`emb_retired` is a plain table, not `emb_image` and not vec0: 0 of its rows are
live images and 0 overlap `emb_image`, so `dupes.vectors()`, `outliers.isolation`,
`dupes.veto`/`rescore`/`semantic`, `finetune` and browse's `/similar` all still
load exactly the live corpus. Pinned by `test_retire_keeps_the_vector_it_forgets`
on a fresh store - the live corpus carries 251 `emb_image` rows with no image,
one batched embed pass that raced a retirement, which predates this and is not
its.

**3. Entry 45's yardstick, and it does not clear.** Both models trained on the
biased strata and read on the unbiased random stratum alone, paired on the
identical 5,079 cards, held out **272** random (98 reject / 174 keep). `C` chosen
by CV on the training portion only, never touching the held-out cards:

| instrument | held-out AUC | C |
|---|---|---|
| 1152-d embedding | **0.8984** | 0.001 |
| 22 scalars + cos | **0.8791** | 1.0 |
| difference | **+0.0193** | |

Paired bootstrap 95% CI on the difference - one resample of the cards per
iteration with both models read on it, so their correlation is kept rather than
assumed away - is **[-0.0109, +0.0512]**. It straddles zero. Per CLAUDE.md this
is not "no difference": **this sample cannot resolve an effect smaller than
±0.0512 AUC**, and the difference observed is +0.0193, well inside it. The
scalars read 0.8791 here against § 14co's 0.8719 because the paired card set
differs - 272 held out rather than 280, and the keep-mask now admits recovered
cards.

**The binding constraint is the size of the random stratum, not the model.** The
interval's half-width is ±0.031 at n=272; resolving +0.0193 needs it under
~0.019, which is n≈**700** - about 450 more uniform cards. That is the same draw
entry 43 prices at ~3,000 for pinning the base rate, so it is a fraction of an
already-wanted sample and not a new cost. Until then the embedding is **not**
promoted: it is not worse, and the data cannot say it is better.

Nothing was retired for this. A better ranking changes what is worth asking
about, never the bar, which stays two looks at lb >= 0.95.

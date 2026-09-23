# 6b. `reject` — would a person throw it away

`pad/reject.py`: the combined gate `probes/gate_five.py` froze
(v4, `.gate_combined_v4.pkl`; v1 is docs/measured/bookkeeping.md § 14es) replayed over the
stored vector, `image_stats`, the file scalars and pixilart's metadata. It
writes `images.reject_p` and `reject_at` for every embedded, measured row.

It pends on `measured_at` as well as `embedded_at` because `image_stats` is a
third of its input and a row scored on NaNs would never be rescored; `clean`
clears `reject_at` when a re-clean drops the vector and the stats, which 5 of
the first 720 band cards had had done to them within hours of being scored.

**Armed on spriters and pixilart**, 2026-09-23, per source: `reject.CUT`
spriters p >= 0.71, pixilart p >= 0.77. v2 was armed on pixilart alone at
0.86, judged by the precision of the retired pile (look three, TODO entry 96).
v4 is judged by the owner's five scores (1-5; a reject is 1, both ways 2):
out of fold, spriters' cut retires 90% / 62% / 13% / 1.6% / 0 of scores 1-5
(7 of 464 4-5s; ~44% of spriters arrivals, 73% of their rejects, 9% of their
keeps), pixilart's 90% / 30% / 13% / 1.5% / 0 (2 of 237 4-5s). Reddit's
1%-loss cut is p >= 0.05, so it is not armed.
It retires live arrivals since
`reject.SINCE` over the cut through `ingest.retire_family` as it scores them,
and never an image a person has answered. `pad reject-gate` prints what the
cut takes of the rows already scored, and `--apply` retires them.

Rate: ~1,000 rows/s a call beside the running pipeline, but the lane gives it one
20k call every ~12 min (2026-09-23), so the 6.2M spriters and pixilart rows
added since `SINCE` are ~2.5 days, newest first (20k in ~20s: the vector
range scan, the feature read, ~4s of model, one `unnest` UPDATE - as 20k
single-row UPDATEs the stamp alone was 26s). Behind `medium` on the lane because
it is the costlier of the two and neither reads the other's output - it
replays medium's frozen round itself.

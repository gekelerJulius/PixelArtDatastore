# 6b. `reject` — would a person throw it away

`pad/reject.py`: the combined gate `probes/gate_five.py` froze
(v4, `.gate_combined_v4.pkl`; v1 is docs/measured/bookkeeping.md § 14es) replayed over the
stored vector, `image_stats`, the file scalars and pixilart's metadata. It
writes `images.reject_p` and `reject_at` for every embedded, measured row.

It pends on `measured_at` as well as `embedded_at` because `image_stats` is a
third of its input and a row scored on NaNs would never be rescored; `clean`
clears `reject_at` when a re-clean drops the vector and the stats, which 5 of
the first 720 band cards had had done to them within hours of being scored.

**Armed on the whole corpus**, 2026-09-23: every source at `reject.DEFAULT`
p >= 0.71, pixilart at its own `reject.CUT` p >= 0.77. v2 was armed on
pixilart alone at 0.86, judged by the precision of the retired pile (look
three, TODO entry 96). v4 is judged by the owner's five scores (1-5; a reject
is 1, both ways 2): out of fold, spriters at 0.71 retires 90% / 62% / 13% /
1.6% / 0 of scores 1-5 (7 of 464 4-5s; ~44% of spriters arrivals, 73% of
their rejects, 9% of their keeps), pixilart at 0.77 90% / 30% / 13% / 1.5% / 0
(2 of 237 4-5s), reddit 95% / 82% / 2% / 0 / 0 of 1,032 goods, pixeljoint
none of 450 goods. Reddit-authors lost 3 of 112 goods out of fold, so it was
read on its own deck first: 200 cards uniform over its p >= 0.71 scored
187 / 10 / 3 / 0 / 0. It retires live rows over the cut through
`ingest.retire_family` as it scores them, and never an image a person has
answered or a p an earlier model left (`reject_at` NULL). `pad reject-gate`
prints what the cut takes of the rows already scored, and `--apply` retires
them. The first batch, arrivals since 2026-09-09 on spriters and pixilart,
went out as `reject_gate:v4 spriters p>=0.71 pixilart p>=0.77`; everything
after as `reject_gate:v4 p>=0.71 pixilart p>=0.77`.

What it actually retired, read blind: 200 of the first batch's own
retirements (all pixilart, `gate_deck.py --retired`, `/label?q=again`) were
185 rejects and 15 keeps - 0.925 bad (Wilson 95% [0.880, 0.954]). The keeps
sit low: 15 of the 124 under p 0.95, none of the 76 over it. The 15 were
restored with their families, and their answer keeps the gate off them.

Rate: ~1,000 rows/s a call beside the running pipeline, but the lane gives it one
20k call every ~10-12 min (2026-09-23), so the ~6.2M-row corpus backlog would be
~2 days of lane share. `pad reject-gate --backlog` runs the stage in a loop
instead (`./gpu-job.sh reject-backlog ...`; no card), newest first (20k in ~20s: the vector
range scan, the feature read, ~4s of model, one `unnest` UPDATE - as 20k
single-row UPDATEs the stamp alone was 26s). Behind `medium` on the lane because
it is the costlier of the two and neither reads the other's output - it
replays medium's frozen round itself.

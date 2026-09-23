## 14er. Embedding before `clean` fails its kill-gate: the gates flip on half as many rows as they retire

*2026-09-23, `probes/raw_embed_gate.py`, option C of the arrival-filter plan.*

The idea: run `embed-image` on the original file, before `clean`, so the
medium and reject heads retire an image before the CPU lane pays for it. 39%
of what `clean` finished in the week before was retired afterwards. It only
works if a head reads the same verdict off the raw file's vector as off the
cleaned one's.

Sample: 3,000 rows added in the last 7 days whose `clean` changed the pixels
(`clean_path <> path` - a row it left alone embeds the same file either way),
live and retired, 397 of them animated. Stored vector against a fresh embed of
`path`, on the card at 944 img/min.

cos(raw, clean): p5 **0.861**, p50 **0.994**; GIFs p50 **0.894** - the montage
is a different picture from the first frame, not a noisier one.

| gate | rows | clean retires | raw retires | flips | (+raw only / -clean only) |
|---|---|---|---|---|---|
| medium p < 0.5 | all 3,000 | 0.052 | 0.066 | **0.030** | +66 / -24 |
| | still | 0.050 | 0.066 | 0.022 | +48 / -8 |
| | gif | 0.063 | 0.068 | 0.086 | +18 / -16 |
| head77 top 20% | all | 0.200 | 0.212 | **0.043** | +82 / -47 |
| head77 top 10% | all | 0.100 | 0.114 | 0.029 | +65 / -23 |
| head77 top 5% | all | 0.050 | 0.058 | 0.016 | +36 / -13 |
| | still | 0.051 | 0.053 | 0.006 | +10 / -5 |
| | gif | 0.040 | 0.086 | 0.086 | +26 / -8 |

(head77's live cut is a share of a tier, so it is replayed as the clean-score
quantile that retires the same share.)

**The flip rate is the yardstick against the retire rate, and it is far from a
small fraction of it:** medium flips 3.0% of rows while retiring 5.2%, so 58% of
a raw-vector retirement set would differ from the clean one's; head77 at 20%
flips 21% of its own set. The flips run one way - the raw vector retires more
(+66 against -24 for medium) - so before `clean` the gate would take rows
`clean` would have saved. Stills at head77's strictest cut (0.6% flips against
5.1% retired) are the one cell that survives, and it is too small a share of
arrivals to buy a stage reorder. Not adopted; the gate stays after `clean`.

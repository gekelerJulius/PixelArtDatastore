# § 14ij. Entry 122 read: the tagger clears its bar, florence2 is 10.3 rows/s with the card at 95% and its 11 was a guess about the picking (2026-10-13)

todo/122 held the check § 14hh could not run: after `_caption(chunks=)` gave
florence2 4 chunks a call and the tagger 8, the tagger should read >= 45
rows/s and florence2 >= 11, with the card beside each.

**The tagger was already read.** § 14hq measured it on the same runner with
the same `chunks=8`: **57.4 img/s at 93%, 191 W** over 6,144 rows, against a
forward of 57.9 alone. The bar was 45 and the revert line 40. Not re-run.

**florence2, three cells.** `probes/throughput_matrix.py caption-florence2
--secs 200`, pipeline stopped, llama-swap unloaded, scrapers up, 2.40M rows
pending. Lines in `logs/throughput-matrix.log` ("entry 122 cell").

| cell | rows | wall | rows/s | card |
|---|---|---|---|---|
| 1 | 2,048 | 200.3s | 10.2 | 95%, 185 W |
| 2 | 3,072 | 297.1s | 10.3 | 94%, 185 W |
| 3 | 3,072 | 294.5s | 10.4 | 95%, 185 W |
| pooled | 8,192 | 791.9s | **10.3** | |
| § 14hq, one cell | 1,024 | 100.3s | 10.2 | 95%, 178 W |

The cells span 0.2 rows/s, a third of the 0.7 the stage is short of its bar,
so the miss is not noise: florence2 does not reach 11. The card is at 94-95%
in every cell, so what is left is the model and not the runner. § 14hh's 11.5
was 26.5s of chunk less ~5s of picking; the picking is gone (the select is
an ordered index scan since § 14hq's revision 0016) and the rate moved from
9.7 to 10.3, so the picking was ~1.5s of that chunk, not 5.

**In the pipeline it is 9.66.** 134 back-to-back 1,024-row calls in
`logs/pad-pipeline.log` (intervals between consecutive `[gpu]
caption-florence2: 1024` lines with no other `[gpu]` line between): p10 104s,
p50 **106s**, p90 108s. That is 6% under the standalone rate, with no card
reading beside it - the vec lane's `embed-image` shares the card, and that is
a candidate, not a finding.

**What it prices.** 2,398,841 pending is **64.7 h** at 10.3 and 69.0 h at the
pipeline's 9.66; at the bar's 11 it would have been 60.6 h. The stage is
behind `caption-qwen3-vl` in the lane either way (§ 14hv).

The multipliers stay: the entry's revert condition was the tagger under 40.

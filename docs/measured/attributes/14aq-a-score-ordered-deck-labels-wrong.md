# § 14aq. A score-ordered deck labels the wrong end, and log bins say by how much (2026-09-07)


`dither` and `edges` were both drawn `ORDER BY score DESC`, which fills the
minority class fast and then labels the same handful of rows forever. Binning
the two columns by log score - both are power laws, so equal-width bins put 92%
of `aa` in one bin and 19 of 20 *equal-mass* quantiles of `dither` below 0.0153
- shows what that bought:

| bin | `edges` corpus | labels | `dither` corpus | labels |
|---|---|---|---|---|
| 0.010-0.018 | 125,159 | 7 | 22,361 | 15 |
| 0.018-0.032 | 231,722 | 11 | 13,512 | 5 |
| 0.032-0.056 | 172,257 | 8 | 8,631 | 6 |
| 0.056-0.10 | 35,361 | 6 | 4,988 | 3 |
| 0.10-0.18 | 16,167 | 4 | 2,210 | **0** |
| 0.18-0.32 | 3,572 | **0** | 716 | 44 |
| 0.32-0.56 | **402** | **87** | **160** | **132** |
| 0.56-1.00 | **16** | **7** | **48** | **40** |

94 of `edges`' 170 labels sit in two bins holding 418 corpus rows between them,
and the 3,572-row bin below them has none. **This corrects § 14an's "more dither
labelling buys nothing"**: that was true of the top-first deck, which has
answered 202 of the 239 rows above 0.30 and has nothing left to serve. It is not
true of the column - the 0.10-0.18 bin is 2,210 unlabelled rows with zero
answers, and it is nearer the threshold than anything already labelled.

`browse.label_queue()` now orders the `SCORED` decks by
`(labels already in this row's bin) + row_number() over (partition by bin)`,
which fills from the sparsest bin and keeps the bins level within one deck. The
`row_number()` half is load-bearing: on the label count alone every empty bin
ties, and the § 2c hash then serves them in proportion to bin size, which is the
unbiased draw again with extra steps. Both decks now return 400 ids spread over
14 bins (`edges` 22-33 per bin, `dither` leaning 40-45 into the sparse
0.018-0.18 band) instead of 400 from the top two. Cost is 2.09s -> 3.03s per
deck build, once per 400 cards.

The labels stay a stratum and still do not pool with the § 2c draw - more so,
not less. They are reconstructible exactly because the score is stored:
precision at a coverage is the per-bin positive rate reweighted by the corpus
histogram above, which is a tighter estimate than the top-first deck could give,
but it is never the raw count.

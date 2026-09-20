# § 14aj. Entry 30's outline question is settled; the dither deck was never running (2026-09-07)


263 more `outline`/`dither` answers arrived (177 `outline`, 273 `dither`,
against 89 and 101 at § 14ab). Two results, and one of them is a bug report
against the previous day's work.

**`outline` clears its baseline and the probe is SigLIP2, not tags.** n=158
non-`unclear`, majority 0.544, and the baseline CI needs > 0.624 to be beaten:

| features | d | accuracy | 95% CI | McNemar | AUC |
|---|---|---|---|---|---|
| SigLIP2 | 1152 | **0.791** | [0.719, 0.852] | 52/13 p<0.001 | 0.848 |
| wd-tagger tags | 65 | 0.627 | [0.546, 0.702] | 50/37 p=0.198 | 0.651 |
| both | 1217 | 0.766 | [0.692, 0.829] | 50/15 p<0.001 | 0.844 |

§ 14ab's estimate was right to the label: it said ~120 non-`unclear` answers
would resolve it, and 158 did. Tags stay inside the baseline CI and adding them
to SigLIP2 *costs* 2.5 points, so the answer is one instrument, not two. As a
conditioning token it is better than the accuracy suggests - precision at
coverage 0.50 is **0.899 [0.810, 0.955]** over 518,679 rows, and 0.937 at
coverage 0.40 (413,630 rows), because the alternative to a wrong token is no
token (`probe_cov.py`).

**`dither` did not move, because `/label?q=dither` was serving the plain § 2c
draw.** The score-ordered branch was added *after* `if mode == "attrs" or mode
in facets.ASKED:`, and `dither` is in `facets.ASKED` - so the first branch
swallowed it and the sub-deck code was unreachable. 171 cards went through the
uniform draw and returned 21 positives in 263 answers: **8.2%, the base rate**,
which is exactly the enrichment the sub-deck exists to avoid paying for. One
`and mode != "dither"` fixes it; the deck now opens on scores 1.000, 0.942,
0.939 where it was opening on 0.0195, 0.008, 0.007.

The silver lining is that all 266 existing `dither` answers are the unbiased
draw and pool with everything else. `stats.dither` on them scores **AUC 0.776
[0.642, 0.887]**, consistent with § 14ab's 0.785 on a third the positives.
Accuracy is the wrong ruler at 8% prevalence - the majority baseline is 0.918
and beating its CI needs 0.949 - and no learned probe comes close: SigLIP2 AUC
0.652, tags 0.545, the four hand features 0.703. **The pixel feature is still
the best dither instrument in the store.**

**What it would take.** The AUC half-width is 0.122 at n1=21, so +-0.05 needs
about **125 positives**. The corpus has 55 rows scoring >0.5, 220 >0.3 and
2,757 >0.1 (`clean_path`, non-sheet, `notpix < 0` - the deck's own population),
so the top of the fixed order is a few hundred cards deep and no more: the
detector is an enrichment tool with low recall, not a classifier. Those labels
are a biased stratum and do not pool with the 266 above.

**Still open on the same key:** `viewpoint` 0.721 [0.599, 0.823] against a
0.632 majority needing 0.746 - the closest unresolved one, ~30 answers from
being decided. `edges` is 0.725 against a 0.745 majority at n=51 after the
`edges@v1` retirement, with no signal yet.

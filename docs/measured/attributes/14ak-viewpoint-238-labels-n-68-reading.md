# § 14ak. `viewpoint` at 238 labels: the n=68 reading was optimism (2026-09-07)


300 `viewpoint` answers now (was 101 at § 14ab, 71 at § 14ad), 243
non-`unclear`. § 14ad said ~30 more would decide it. 170 more arrived and the
estimate went **down**:

| n | features | accuracy | 95% CI | baseline | needs |
|---|---|---|---|---|---|
| 68 | SigLIP2 | 0.721 | [0.599, 0.823] | 0.632 | 0.746 |
| 238 | SigLIP2 | 0.651 | [0.587, 0.712] | 0.592 | 0.655 |
| 238 | tags | 0.609 | [0.544, 0.672] | 0.592 | 0.655 |
| 238 | **both** | **0.676** | [0.613, 0.735] | 0.592 | 0.655 |

SigLIP2 alone now *fails* the threshold it looked close to at n=68 - the small
sample was flattering it by 7 points. Only the combined feature set clears, at
0.676 with McNemar 36/16 p=0.008, and it clears by 0.021. **This is the
opposite of `outline`** (§ 14ad), where tags were inside the baseline CI and
adding them cost 2.5 points; there is no general rule about the two feature
sets, only a per-attribute one.

**What it actually learned is flat-vs-not.** Per class, out of fold:

| class | n | precision | recall |
|---|---|---|---|
| flat / no projection | 141 | 0.77 | 0.90 |
| perspective | 32 | 0.50 | 0.44 |
| three-quarter | 16 | 0.64 | 0.44 |
| top-down | 10 | 0.67 | 0.20 |
| side view | 39 | **0.28** | **0.23** |

`side view` is the failure and it is not a labelling problem: `flat` and `side
view` are a `facets.ALIKE` pair precisely because the boundary is thin, and
scoring leniently confirms the probe is not being cheated of anything -
**0.782 lenient against a 0.756 lenient majority baseline**, a 2.6-point gap
where the strict gap is 8.4. Most of the strict win is `flat` recall.

As a conditioning token it is usable anyway, for `probe_cov.py`'s reason:
precision **0.832 [0.752, 0.894] at coverage 0.50** (518,677 rows), 0.915 at
0.30, 0.979 at 0.20. `unclear` is 57/300 = 19% of answers, the highest of the
four questions.

**Ranking of the four after 2026-09-07's labelling:** `outline` resolved and
strong (0.791, AUC 0.848); `viewpoint` resolved and weak (0.676, and only
combined); `dither` unresolved but with a working instrument that is not a
learned probe (`stats.dither` AUC 0.776); `edges` unresolved with no signal at
n=51.

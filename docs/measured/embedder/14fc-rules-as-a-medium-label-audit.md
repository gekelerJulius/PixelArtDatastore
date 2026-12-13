# § 14fc. The file's measurements as a medium-label audit: 61 cards at the front of the re-asks, 15 that cleanlab had not dealt (2026-09-27)

TODO entry 104.3: a medium label that the file's own evidence contradicts is
asked again first, whether or not the evidence lifts an AUC (§ 14fa: it does
not). There are two rules, `answers.AUDIT`, with thresholds taken from the
entry's words rather than fitted to the labels they audit:

* called pixel art, but `NOT was_lossy AND true_colors > 256 AND pixel_scale <= 1`
* called not pixel art, but `pixel_scale >= 2 AND true_colors <= 12 AND 0 <= aa < 0.01`

**The leak, and how it is handled.** § 14fa's lesson applies here too.
Retired not-pixel rows lack `true_colors` 7.3% of the time and `aa` 16.2%,
against at most 0.4% for any other class or state. A rule that read the gap
would be auditing retirement, not the file, so a NULL never fires (plain SQL
comparison, no `coalesce`). The cost is that the second rule cannot see up to
16% of the retired not-pixel labels. Which cards can be dealt is decided as
for every re-ask (`answers.draw`: newest answer at least 7 days old, file on
disk), and that also bears on the class: `pad purge` took more retired files
from one side than the other (§ 14fb).

`probes/medium_audit.py`, over `medium.labels` (12,541):

| rule | fires on | its label is | contradicted | askable | already in `--ranked` 200 |
|---|---|---|---|---|---|
| lossless, > 256 colours, no grid | 3,768 (1,983 live) | 26% pixel art | 968 | 50 | 39 |
| exact grid, <= 12 colours, no AA | 587 (463 live) | 26% not pixel art | 154 | 11 | 7 |

**Neither rule is strong evidence on its own.** A quarter of each rule's
firings carry the label it calls wrong, and most of those will be right: large
native pieces with gradients pass the first rule, and line art and UI at a
2x grid pass the second. That is what the re-ask measures, not a reason to
drop them. And they mostly agree with cleanlab: 46 of the 61 askable are
already in the 200 cards `--ranked` dealt. So the rules add **15 cards**
cleanlab missed, and put the rest ahead of the uniform band.

**Dealt** (`pad reask --deal medium --audit`): all 61 went ahead of every card
already dealt (conf -61..-1), tagged `audit`. Uniform and ranked deals are
tagged too from now on. The 328 dealt before bands existed read as `medium`,
because the day's two deals cannot be told apart after the fact.
`pad reask` prints each band's flip rate with its exact interval
(`answers.band_flips`). **The yardstick is the audit band's flip rate against
the uniform one, and it needs the cards answered.** On 61 cards it can show a
band flipping at 30% against a uniform 10%, not 15% against 10%.

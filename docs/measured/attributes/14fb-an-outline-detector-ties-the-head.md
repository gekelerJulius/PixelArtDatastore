# § 14fb. An outline detector from the pixels ties the learned head, and 177 answers cannot tell them apart (2026-09-27)

TODO entry 104.2. `outline` is a SigLIP2 logistic on the answer key (.7589
accuracy under entry 51's protocol, § 14ey), and an outline is a pixel fact:
the ring of foreground pixels touching the background is darker than what sits
just inside it, and it is drawn in one or two colours. `probes/outline_detector.py`
measures three numbers on the native grid `clean` restored, with the background
from `groups._bg_mask` (transparent pixels, else the modal colour):

* `dark` - the share of ring pixels darker in luma, by more than 16 levels,
  than the mean of their 4-neighbours inside the sprite
* `top2` - the share of ring pixels in the ring's two commonest colours
* `ring` - ring pixels over foreground pixels

With no alpha and a modal colour that owns less than half the border, there is
no background to stand on and it **abstains**. 26-35 ms/image on one core.

**The leak, and how it is scored around.** 43% of "no outline" answers sit on
retired rows against 28% of "outlined", and `pad purge` took 20 of the 32
retired "outlined" files against 2 of 36 "no outline"; every "partial" answer
has lost its file. The detector reads no column a retired row lacks, but
whether the file exists depends on the class. So every arm is scored on
exactly the rows whose file opens (177: 95 outlined, 82 not; binary, since
"partial" is gone), and `--live` repeats it with no retired row in either
class (131). The head is the shipped protocol, a logistic over the vector with
`facets.CGRID` chosen inside, grouped by variant family. The detector is a
logistic over its own numbers, and "both" appends them to the vector. All
three use the same five folds, three seeds, and a stratified paired bootstrap.

| | rows | head acc / AUC | detector minus head: acc | AUC | both minus head: acc | AUC |
|---|---|---|---|---|---|---|
| covered | 108 | .7099 / .7643 | +.009 [-.083, +.096] | +.044 [-.067, +.158] | +.015 [-.003, +.037] | +.001 [-.026, +.029] |
| every row, abstention a feature | 177 | .7288 / .8072 | -.023 [-.102, +.053] | -.064 [-.154, +.029] | +.006 [-.009, +.023] | +.010 [-.007, +.026] |
| covered, live only | 85 | .7569 / .7232 | -.031 [-.078, +.008] | +.039 [-.101, +.182] | +.000 | +.004 [-.007, +.016] |
| every row, live only | 131 | .7226 / .7688 | -.081 [-.168, +.005] | -.068 [-.168, +.031] | +.005 [+.000, +.013] | +.002 [-.003, +.008] |

On the covered rows, `top2` alone is AUC .709 (.749 live) and `dark` .632;
`ring` carries nothing (.388). The median outlined sprite has 89% of its ring
in two colours against 52-66%, and 53% of it darker than the inside against
16%. The abstentions are 33% outlined against 67% covered: no background
usually means a scene, which usually has no outline.

**Read with the bounds.** The detector is not worse than the head: on the
rows it covers, its AUC is .04 higher and its accuracy level, and its lower
bound on accuracy against the head is -.08 - a tenth of the ±.09 the interval
spans. It is not better either, and it cannot be shown to be: 108 covered
answers bound a difference only to about ±.09 accuracy and ±.15 AUC. The one
narrow interval, appending the detector to the vector, is +.006 [-.009, +.023]
accuracy: bounded to a sixth of the head's gap to the 0.86 inter-annotator bar
(§ 14ab). **Not adopted, and the corpus pass is not booked.** It is 6.56M ×
~30 ms, about 55 core-hours, or 4.6h on the twelve free cores, and it has
nothing yet to buy. Like the rest of § 14ey's heads, outline is limited by its
label count. The next outline answers are what would move this; the probe
re-scores in a minute when they exist.

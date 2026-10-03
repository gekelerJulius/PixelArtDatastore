## 14gr. The gates empty clusters a person would empty: 1.1% of their scored retirements kept, no more than in the clusters they only thin

`probes/gate_styles.py`, entry 48, 2026-10-03. The owner's neighbourhood
idea: a good image dropped at random is noise, good images dropped with their
whole neighbourhood are a style lost.

**Pass.** A 1-in-20 sample by id of live rows plus the three gates'
retirements (`reject_gate`, `medium`, `reject_suspect`, matched on the reason's
first field - the reason carries the version and cut after a colon, so `reason
IN (...)` matched nothing): **805,444 SigLIP2 vectors**, 393,327 live, 276,938
reject_gate, 89,996 medium, 45,183 reject_suspect. `dupes.vectors` grew
`live=False` to read retired rows. `MiniBatchKMeans(1000, batch_size=8192,
n_init=3)` on cores 8-19, 20 GB scope, beside the running pipeline.

**Time.** Load 144s; k-means **37 min**, nearly all of it the three k-means++
inits - the minibatch loop converged at step 304 of 9,832. The ~10M pass the
entry feared was never needed: at 1 in 20 a cluster of 50 sampled members is
~1,000 corpus images, and 992 of the 1,000 clusters clear that.

**Clusters by the share the gates left live** (pooled 0.488; corpus images =
sampled x20, live and retired together):

| live share | clusters | corpus images |
|---|---|---|
| < 2% | 151 | 2,217,420 |
| 2-10% | 123 | 1,983,700 |
| 10-30% | 105 | 1,749,880 |
| 30-60% | 148 | 2,585,580 |
| 60-90% | 309 | 5,191,380 |
| >= 90% | 156 | 2,379,340 |

So the gates do empty whole neighbourhoods: **274 clusters, 4.2M images, are
at or under 10% live.** Whether that is a loss is a person's answer, and
31,907 already exist - every image `gate_five.scores` scores, assigned to its
nearest centre. 2,667 of them were retired by a gate. Kept means a plain keep
or a 4-5 (the owner's five-score reading):

| retired, scored, in clusters that are | n | kept by a person |
|---|---|---|
| emptied (<= 10% live) | 1,668 | 18 = **0.011 [0.006, 0.017]** |
| thinned (10-50% live) | 714 | 9 = 0.013 [0.006, 0.024] |
| mostly kept (> 50% live) | 285 | 10 = 0.035 [0.017, 0.064] |

Emptied minus thinned is **-0.002 [-0.014, +0.007]** (Newcombe): the gates
lose no more good images where they wipe a neighbourhood out than where they
thin it, and the bound rules out a gap above 0.7 points - a third of the 2%
4-5 rule the gates are held to (§ 14fl). Emptied minus mostly-kept is -0.024
[-0.053, -0.007]: the clusters a gate empties hold *fewer* keepers, which is
what a gate that has learnt a neighbourhood is junk should look like. The
emptied upper bound, 1.7%, is under the same 2% rule.

**The one candidate lost style.** 215 of the 274 emptied clusters have a
scored retired member, 11 have one a person kept, and only one has more than
two: **cluster 552**, ~13,820 images, 3.3% live, spriters' rips, retired by
medium 52% / reject_gate 22% / reject_suspect 23%, kept **5 of 9 [0.21,
0.86]**. Examples 182040, 193300, 205960, 251720. That is a deck of a few dozen
of its retirements, not a pass.

**What it cannot see.** The scored images came from decks that pointed
somewhere, so the three rows compare clusters, not an absolute loss rate. And
SigLIP2 clusters by content more than rendering, so a lost *rendering* style
spread across content clusters would not empty any one of them.

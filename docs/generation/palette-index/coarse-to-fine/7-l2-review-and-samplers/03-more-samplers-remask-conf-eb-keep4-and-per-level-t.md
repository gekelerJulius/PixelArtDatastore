# More samplers: remask, conf, eb, KEEP4 and per-level temperature (owner, 2026-11-15 08:35)

previous: [Soft rounds, gibbs, and diffusion (2026-11-15)](02-soft-rounds-gibbs-and-diffusion-2026-11-15.md) · part 3 of
[Coarse to fine, part 7: Review of L2, and the samplers (2026-11-15 morning)](../7-l2-review-and-samplers.md)

Each one asks where a draw's budget of forward passes goes. All of them are in `sample_any` behind `SAMPLER` or an env
flag, and all are on the gap48 suite list at T 1.0 on real 4 px layouts.

| arm | what it does | forwards a draw | expect |
|---|---|---|---|
| `remask REMASK_R=16` | gibbs lattice pass, then 16 rounds of four 2x2-quarter passes. Each pass scores every cell of its quarter by p(current a given the rest) and redraws the least likely 10%. This is ReMDM's remasking, aimed at the cells the model thinks are wrong rather than at random ones. | 64 + 64, the same as gibbs SWEEPS=1 | beats gibbs at equal forwards on stat_gap and the struct critic; lone cells and seams are what it should find. Risk: it erases rare but right detail, because rare is also unlikely, which would show as sig_clusters falling |
| `conf` | MaskGIT: 16 passes on a cosine schedule. Each pass commits the hidden cells whose drawn a is likeliest, ranked with Gumbel noise whose scale falls from 4.5 to 0. | 16 | **worse** coverage than gibbs. Flat cells are the most confident, so they commit first and pull the rest flat, which is the cluster-27 rut. It is the cheapest arm, so a small loss would still be news for the time budget |
| `eb` | entropy-bounded: each pass commits the lowest-entropy hidden cells while their summed entropy stays under 200 nats a crop, and commits everything at pass 64 | adaptive, 6-13 on the smoke net | sits between conf and gibbs: flat areas go in few passes, detail in many. The pass count itself is a reading of how much of a scene is detail |
| `gibbs KEEP4=1` | the raster KEEP4: a slot is allowed only while the 4 px parent can still be its block's majority, given the block's hard cells | as gibbs | ends the 2-4% parent contradictions. Whether it helps the suite says whether those contradictions were the tell or a symptom |
| `gibbs LVL_T=1.2,1.1,1.0,0.9` | lattice-pass temperature by level, coarse to fine: variety in the layout, care in the detail | as gibbs | more sig_clusters coverage at little stat_gap cost. If stat_gap rises with it, the coarse level was already at its right entropy |
| `remask REMASK_R=16 KEEP4=1` | both | as remask | the combination, if both help |

KEEP4 in any order is a different rule from raster's, where the block's later cells are known to be unknown. Here the
rule assumes every unknown cell of the block will still go to the parent. A sampler that commits two cells of one block
in the same pass (conf, eb) breaks that assumption, so under KEEP4 those samplers commit at most one cell per block per
pass and get up to 4 extra passes to finish.

CPU smoke test (untrained net, 16x16 crops, parents drawn from allowed slots): every arm produces valid cells. The share
of whole blocks whose parent is the majority is 0.01-0.04 without KEEP4 and 1.00 with it, for all five samplers.

Next steps by outcome:
* remask beats gibbs at equal forwards: it becomes the default sweep, and REMASK_FRAC and R are swept on the probe.
* conf or eb comes within the seed spread of gibbs: the cheap sampler is the deploy default (8x fewer forwards).
* LVL_T helps: try a steeper schedule, and the same split on L4's soft output once it exists.
* Held for later: best-of-N by typicality (4x the draw cost). Pick the draw whose token stats sit closest to the reals'
  means, never the likeliest, which is the flattest.

The ANY trainer's first suite (08:30, 25 min after its warm start) read stat_gap 0.526, DINO FD32 42.0 and struct_auc
0.993, against raster eval5's 0.18, 18.6 and 0.59. That is the cost of a new task on raster weights, not a verdict. The
3.2 h run's last eval is the read.

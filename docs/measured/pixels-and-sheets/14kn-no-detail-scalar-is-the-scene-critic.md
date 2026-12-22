# § 14kn. No single detail number is the scene critic: the owner's taste axis tracks it across arms (rho -0.80) but projecting it out of the best arm moves nothing, and busier draws score worse (2026-10-28)

`probes/detail_proxy.py` asks whether a cheap scalar could stand in for bench.py's SigLIP critic on
scene128. Candidates: the ten named pixel stats bench already stores, and three linear readouts of the
SigLIP vector - the owner's 1-5 `pref` (pref.model's ridge on 121,269 answers, cv r2 0.696),
`image_stats.edge_density` (ridge on 30,000 gated rows, cv r2 0.619) and the text direction
"detailed pixel art" minus "simple pixel art". Each is the fakes' mean minus the bench reals'.

There is no human detail label. `pref` is the closest thing, and on the bench reals it is
uncorrelated with every pixel detail stat (|rho| <= 0.12, edge +0.12) - on scenes taste is not density.

**Across 33 scored arms** (Spearman with the arm's SigLIP AUC; arms share lineage, so not 33
independent points):

| gap | rho | median gap |
|---|---|---|
| pref | -0.80 | -0.166 (every arm below the reals) |
| edge_density (vector) | +0.77 | -0.004 |
| text "detailed - simple" | +0.74 | -0.001 |
| Lrange | -0.74 | +0.014 |
| chroma | -0.69 | +0.006 |
| edge share (pixels) | +0.61 | +0.066 |
| dither | +0.23 | -0.003 |

Higher edge density goes with a *worse* critic score: the arms SigLIP catches most easily (k1 0.979,
k2 0.950) are over-busy, which is § 14ke's speckle, not missing detail. The sprites' finding (§ 14jx:
fakes too sparse) has reversed sign on scenes.

**Inside the best arm it is no proxy.** On `s128_k2_ddo` (critic 0.916 refitted here), pref separates
fakes from reals at only 0.565, edge density at 0.520 and the text direction at 0.520; per image they
track the critic's score at rho +0.06 / +0.19 / +0.23; and the critic **with the pref direction
projected out is still 0.916**. On sprites the same projection took it to 0.474. On the older arms
pref is part of the tell (k2: fakes rho -0.40, AUC 0.596; k1 0.763) and DDO removed that part.

So a detail scalar is a diagnostic for a regressing arm (more busy, lower taste) but cannot rank
arms near the frontier, where the gap needs 8-16 PCs (§ 14ke) - and the critic it would replace is a
logistic on vectors that cost one embed, so the draw, not the critic, is the cost to cut.

The quality-tuning idea (train on all, finish on the top) is already in the data: `iris_caption.rows`
keeps only `pref_pred >= 4.0`, and scene128's reals come from that pool, so the fakes' taste deficit
is the generator falling short of a set that is already the top, not a mixed training set. A
further-tilted finish would move off the bench's own distribution, which is why entry 162's dense arm
was dropped.

# 14ko — PLAN's florence2 paragraph contradicts its title on a detail 0.185 of the time; that reaches 4.4% of training visits

**Claim.** Among the florence2 paragraphs that `caption_conflict.plan` keeps (the ones that agree with the qwen3-vl title
on the subject), **37 of 200 contradict the title on a detail: 0.185 [0.134, 0.246]**. A detail here is a count,
species, action, object or setting. Agreement on the subject held for 200 of 421 rows read, so 0.475. With PLAN=0.5,
about **0.5 × 0.475 × 0.185 ≈ 4.4%** of training visits get a caption that disagrees with itself on a detail. The
title's own subject error is 0.272 (§ 14hu), six times as large, so cleaning florence2 cannot be what fixes hour
30's detail misses.

**Why asked.** Hour 30's Iris draws (todo/180) miss the prompt on details: species, counts, actions and setting. The
owner asked (2026-11-03) whether the mixed captions, a short qwen3-vl title plus a long florence2 paragraph, are
teaching that. `agrees()` checks only the subject noun.

**Method.** `probes/caption_detail_conflict.py` reads Iris' training pool: gated, lossless, pref_pred ≥ 4, sides
128–512, `TABLESAMPLE SYSTEM (2) REPEATABLE (0)`, shuffled with seed 0. It keeps the first 200 pairs that agree.
One judge (Claude) read each title against its paragraph and marked a contradiction only where the paragraph states
something the title rules out. An omission does not count, and neither does a vague reading ("objects, possibly a
hammer").

Contradicting indices into `scratchpad/caption_detail_conflict.json`:

* 0–99 (23): 4, 14, 23, 26, 27, 29, 30, 33, 36, 39, 44, 47, 51, 55, 56, 65, 66, 71, 79, 85, 87, 90, 99
* 100–199 (14): 117, 118, 123, 128, 129, 130, 149, 162, 174, 178, 182, 185, 188, 199

Examples: a snowman's brown hat read as red; a ukulele as a guitar; a crab underwater as one on a beach; an octopus
at a desk as one on a bed; a western saloon as a motel with a parked car.

**Limits.** There is one judge, and the halves differ (0.23 [0.15, 0.32] against 0.14 [0.08, 0.22]). Read that as
judge drift as well as sampling, and treat 0.185 as ±0.06 at best. Borderline calls, such as a T-rex with a "long
neck" or a sword where the title says torch, were left out, so the rate is a lower bound on "any detail wrong". It
measures disagreement and not truth: where the two disagree, either captioner may be the one that is wrong.

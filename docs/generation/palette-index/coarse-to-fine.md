# Coarse to fine: set a block's colour, then fix only what is wrong (2026-11-11)

Part of [the native palette-index model](../palette-index.md). This is the run log of the chain from G6 to today's
L4 -> L2 -> G9, kept as one file per stretch of work. The rules it taught are in
[learnings.md](../learnings.md), and today's state is in [status-2026-11-15.md](status-2026-11-15.md).

**Idea (owner; first recorded as the quadtree of [multiref-and-tokens.md](../multiref-and-tokens.md) § T, restated
2026-11-11).** Assign one token to a large block. Then split the block and change only the parts where that
token is wrong, down to single pixels. A block that is already right is never visited again, so most pixels are
never decided one by one.


| part | what | the outcome in one line |
|---|---|---|
| 1 | [G6, G8 and G9: the last hop (2026-11-11)](coarse-to-fine/1-g6-to-g9.md) | G6 and G8 failed at 4 -> 2 px whatever the view; G9's second token solves 2 px -> pixels; data is not the limit; AUC saturates. |
| 2 | [G10 to G10f: flow on the 2 px map (2026-11-11 - 11-12)](coarse-to-fine/2-g10-to-g10f.md) | Flow matching for the 2 px map; G10b-G10f fix the factorised split, add the palette head, and review three times. |
| 3 | [The restart to G10k: REG, PSAMPLE, CLEAN, CONF, BCOND, structure stats (2026-11-12 - 11-13)](coarse-to-fine/3-restart-to-g10k.md) | REG flat, PSAMPLE not adopted, CLEAN and CONF help, BCOND fixes a/b; the structure stats find the sharpest tell (AUC 0.919). |
| 4 | [G10l to G10t: structure, PG and the sampler's own states (2026-11-13)](coarse-to-fine/4-g10l-to-g10t.md) | The coarse map carries no lines; PG on per-cell logits moves only marginals; G10s trains on the sampler's states; G10t's per-region critic moves nothing. |
| 5 | [Step back, then L4 and L2 (2026-11-14)](coarse-to-fine/5-l4-and-l2.md) | One failure seen nine times (a factorised output cannot draw a layout), so the layout goes to the L4 raster AR; L2 on 4 px maps; REPA, CLU and stage isolation. |
| 6 | [Review of the chain, and L4 SIGC on v1 (2026-11-14 evening)](coarse-to-fine/6-chain-review.md) | What could still stop the chain: unread conditions, a starved L2, the eval share; the first SIGC read. |
| 7 | [Review of L2, and the samplers (2026-11-15 morning)](coarse-to-fine/7-l2-review-and-samplers.md) | Data v2 (2.55M scenes), soft rounds, gibbs, lattice masks, snap, and a queue review. |
| 8 | [ANY against raster (2026-11-15 afternoon)](coarse-to-fine/8-any-vs-raster.md) | ANY's training against its samplers, gap48, the copy-only rows, and the call at T 0.95: raster wins, L4 stays raster. |

New sections go at the end of the last part (now [8, part
2](coarse-to-fine/8-any-vs-raster/02-raster-at-t-1-0-the-copy-only-rows-and-queue50-15.md)). Start
a new part when it nears 300 lines (the docs limit), or when the work moves to a new stage, and add its row here.

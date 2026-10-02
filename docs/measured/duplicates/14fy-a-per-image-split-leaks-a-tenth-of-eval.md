## 14fy. A group-keyed split leaks a tenth of eval; keyed on components it leaks none

`probes/split_leak.py`, entry 91. The set is the single-subject predicate
(live, cleaned, `sheet = 0`, native <= 128): **3,493,797 rows**. The split is
the one `docs/generation/data-selection.md` described, keyed on the sheet
group and per image where there is none, 5% to eval, drawn 20 times.

Only 7 rows of the set belong to a sheet group, so that split is per image
in practice. Share of eval rows with a relative in train, median [min, max]
over the 20 seeds:

| relation | doc's split | component split |
|---|---|---|
| variant family (recolour) | 2.25% [2.16%, 2.31%] | 0 |
| copy family | 0.14% [0.13%, 0.15%] | 0 |
| suspected duplicate (`dupes.last`'s edge) | 8.80% [8.68%, 8.89%] | 0 |
| any of the three | **10.09% [9.99%, 10.20%]** | 0 |
| variant only, after the doc's dedupe rule | 1.28% [1.25%, 1.34%] | 0 |

**The kill line was 0.5% of eval and the leak is twenty times that.** The
last row is what stays if one image per copy family is taken and every
suspected duplicate dropped before the split: still 2.5x the line, because a
recolour is kept on purpose.

The component split keys on `scipy.sparse.csgraph.connected_components` over
sheet, variant and copy memberships and the suspected edges with both ends in
the set. It makes 3,237,793 keys out of 3,493,797 rows, and the largest is
10,457 rows, 0.30% of the set, so no component is big enough to unbalance a
5% eval. The zeros are the check that the probe's edges and the split's are
the same ones, not a measurement.

The spread over seeds is the bound, since each count is a census of one
split. Not counted: a relative reached only through a row outside the set.

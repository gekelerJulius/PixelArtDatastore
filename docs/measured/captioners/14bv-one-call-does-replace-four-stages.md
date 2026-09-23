# § 14bv. One call does not replace four stages: it is 12 points of subject worse, twice (2026-09-09)


Entry 40 proposed collapsing `caption-florence2` + `caption-joycaption` +
`artist-focus` + the merge into one sighted qwen3-vl call, on the argument that
`attrs` exists to reconcile describers that disagree and qwen3-vl already
outranks all of them (§ 2d). `probes/onecall.py` is the kill-gate the entry
shipped with: three arms on the same images, scored with `bench.subject_hit` at
BUDGET=12 against the 866 hand-written `gt-opus` subjects, read as the *paired*
bootstrap difference.

| arm | n=100 | n=300 |
|---|---|---|
| `merged` (the incumbent, no calls) | 0.4600 [0.3600, 0.5600] | **0.4633 [0.4067, 0.5200]** |
| `onecall` (sighted) | 0.3500 [0.2600, 0.4500] | 0.3400 [0.2867, 0.3933] |
| `blind` (no artist text) | 0.3500 [0.2600, 0.4400] | 0.3933 [0.3367, 0.4500] |
| **`onecall - merged`** | -0.1100 [-0.2200, +0.0000] | **-0.1233 [-0.1833, -0.0633]** |
| `onecall - blind` | +0.0000 [-0.1000, +0.1000] | -0.0533 [-0.1067, +0.0033] |

**The gate is resolved and it says no.** The paired difference is below zero on
both runs and its whole interval is below zero at n=300: the collapsed stage
loses **12.3 points of subject hit rate**, which is a quarter of what the
incumbent scores and eight times the ±0.015-scale differences the same
instrument was asked to resolve elsewhere. The pilot at n=100 already had the
sign and the magnitude - 40 minutes of card total for both, against the day of
building plus a corpus re-caption pass the entry was gated on. The four stages
stay.

**And the artist's text did not help inside the single call.** `onecall - blind`
is -0.0533 [-0.1067, +0.0033] - if anything the *sighted* arm is worse, and the
interval excludes any gain above +0.003. `attrs.ARTIST_FIRST` earns its keep
above the align gate (§ 2f), where a scored phrase is either trusted or
demoted; pasted into a describer's prompt with nothing checking it, it is at
best free. That is also the answer to the entry's second question, stage 11:
whatever `artist-focus` is worth, it is not worth it *inside* a collapsed call.

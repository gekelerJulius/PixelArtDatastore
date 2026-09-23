# § 14z. The neighbour vote is worth +0.078, and the re-embed was worth nothing (2026-09-05)


Entry 26's scorer, and the re-run § 14x was owed on the single-encoder table,
are the same command: both are `-n 1000 --set tags --seed 0`, the identical
draw § 14x used, so every column below is directly comparable with it.
`PAD_DEVICE=cpu` on cores 8-19 with the pipeline holding the card - the whole
run is **3m40s**, of which 41s is the neighbour matmul.

`verify.neighbour` is the fraction of an image's k=16 nearest neighbours whose
*own* wd-tagger row carries the tag being checked. Model-free: the vectors are
stored, the neighbours' tags are stored, and `neighbors.topk` is one
(1000 x 845k) matmul.

| scorer | AUC | 95% CI | pairs | decided | acc | § 14x |
|---|---|---|---|---|---|---|
| `family` | 0.7695 | [0.737, 0.798] | 455 | 0.815 | 0.822 | 0.7695 |
| **`neighbour`** | **0.7526** | [0.732, 0.773] | **1000** | 0.843 | 0.777 | new |
| `cosine` | 0.6111 | [0.592, 0.631] | 1000 | 1.000 | 0.637 | 0.6120 |
| `agree:florence2` | 0.5620 | [0.542, 0.582] | 1000 | 0.410 | 0.651 | — |
| `freq` | 0.5176 | [0.492, 0.543] | 1000 | 1.000 | 0.507 | 0.5175 |

| ensemble | AUC | 95% CI |
|---|---|---|
| without `neighbour` (= § 14x's fit, re-run) | 0.7262 | [0.704, 0.747] |
| **with `neighbour`** | **0.8038** | [0.785, 0.822] |

**The re-embed moved this by nothing, and that is a result with a bound.**
`cosine` went 0.6120 -> 0.6111 and the ensemble 0.7266 -> 0.7262, against a CI
half-width of 0.021 on the same draw: the two-encoder contamination § 14l found
and entry 22 spent 3h52m of card fixing is **1/50th of the CI** on the tag
verifier, and 1/180th of what the neighbour feature is worth on the same scale.
Entry 22 was still right - a corpus embedding table that means two things is
not a defensible artefact, and `dupes`, `variants` and `align` all read it -
but the tag-verification cluster was never what it was costing. Every number
in § 14n, § 14p, § 14r and § 14x can be read as written.

**And the feature nobody had built beat every one that was.** `neighbour`
alone (0.7526) outranks the entire six-feature ensemble it was added to
(0.7262), and its coefficient (+1.379) is the largest in the refitted model by
3.6x. TODO entry 26 predicted "+0.010 is what the last feature was worth"; the
answer is **+0.0776 with non-overlapping CIs**, which is 3.7 CI half-widths.

Why it wins where `family` does not: `family` is the better scorer on the rows
it sees (0.7695) and sees **45.5%** of them - a recolour family is a rare thing
to have - while `neighbour` speaks on 84.3% and needs nothing but a vector.
`design()`'s silence column is what lets the fit use both, and `family?` keeps
a large negative weight in the refitted model, so the two are complements, not
substitutes.

It is also the first scorer here independent of *both* the tagger and the text
tower. `family` asks a near-identical image's tagger row, which measures the
tagger's consistency as much as the tag's truth (verify.py says so); a
neighbour at cosine 0.3-0.8 is a different artwork by a different artist, so a
tag two of them share is evidence about the subject rather than about wd's
priors.

**Repro** — `taskset -c 8-19 env -u PYTHONPATH PAD_DEVICE=cpu
OMP_NUM_THREADS=12 .venv/bin/python -m pad verify --ensemble --set tags -n 1000
--seed 0` is the **with** row (`neighbour` is in `verify.FEATURES` now, so this
is what `--ensemble` fits); the **without** row is the same command at § 14x's
commit, before it was. Swap `--ensemble` for
`cosine,family,neighbour,agree:florence2,freq` for the first table. `neighbors.matrix` used to be pinned to `"cuda"`,
which is why this could not be run beside a pipeline until today; it goes
through `dupes.vectors` now and honours `PAD_DEVICE` like everything else.

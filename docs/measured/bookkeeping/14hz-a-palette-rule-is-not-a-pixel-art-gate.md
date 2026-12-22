# § 14hz. "At most 32 colours" as a hard rule would retire 57% of the owner's true pixel art (2026-10-11)

The owner's question: should real pixel art be defined by a hard rule, a
palette under 32? `probes/palette_rule.py`, each rule against the owner's own
labels first. Colours are `coalesce(true_colors, n_colors)`, the side is the
native one. Rows of every state (the labels grade a gate). Shares are of
labelled rows from decks dealt to grade the models, not a uniform draw; the
corpus lines are a 1% `TABLESAMPLE`.

Share that passes the rule [95%]:

| | n | colours <= 16 | <= 32 | <= 64 | <= 256 | side <= 32px | side <= 64px |
|---|---|---|---|---|---|---|---|
| medium: true pixel art | 200 | 0.210 | **0.430 [0.360, 0.502]** | 0.675 | 0.915 [0.867, 0.950] | 0.035 | 0.120 |
| medium: pixel art | 184 | 0.174 | 0.326 [0.259, 0.399] | 0.495 | 0.755 | 0.049 | 0.239 |
| medium: borderline | 777 | 0.073 | 0.127 [0.105, 0.153] | 0.163 | 0.322 [0.289, 0.356] | 0.004 | 0.033 |
| medium: any other kind | 4,275 | 0.084 | 0.128 [0.119, 0.139] | 0.162 | 0.407 [0.392, 0.422] | 0.005 | 0.018 |
| taste: 5 | 1,359 | 0.187 | 0.347 [0.322, 0.373] | 0.517 | 0.805 | 0.000 | 0.001 |
| taste: 4 | 1,807 | 0.242 | 0.445 [0.422, 0.468] | 0.661 | 0.865 | 0.002 | 0.013 |
| taste: 2 | 1,109 | 0.407 | 0.546 [0.516, 0.575] | 0.647 | 0.812 | 0.115 | 0.298 |
| taste: 1 | 1,848 | 0.503 | 0.552 [0.529, 0.575] | 0.596 | 0.780 | 0.319 | 0.442 |
| corpus: live, passes the gate | 93,341 | 0.441 | 0.624 | 0.724 | 0.851 | 0.051 | 0.137 |
| corpus: retired by the reject gate | 69,784 | 0.578 | 0.652 | 0.708 | 0.814 | 0.121 | 0.216 |

* **A 32-colour rule fails the owner's own labels**: it keeps 0.430 of true
  pixel art and 0.35-0.45 of the 4s and 5s, and passes *more* of the 1s and 2s
  (0.55) than of the 5s. Few colours is what a blank, a flat icon and a
  tiny reject have too.
* **It does not agree with the reject model either**: the rows that gate
  retired pass the rule as often (0.652) as the rows it kept (0.624).
* **A size rule is worse**: 3.5% of true pixel art and none of 1,359 5s is
  32px or under.
* **What survives is a ceiling, not a definition**: `colours <= 256` keeps
  0.915 [0.867, 0.950] of true pixel art and removes 0.59 of the other kinds
  and 0.68 of borderline. Both models already read the count as a feature
  (`reject.SCALARS`), so its worth as a hard rule on top of them is the
  0.149 of gated live rows over 256, which nobody has labelled as a set.

## 64 colours, and what is above it (by eye, 2026-10-11)

`colours <= 64` keeps 0.675 [0.605, 0.739] of true pixel art, 0.517
[0.490, 0.544] of the 5s and 0.661 [0.638, 0.683] of the 4s, and still passes
0.596 of the 1s. `probes/palette_sheet.py` laid out the labelled rows *above*
64 for a look - my eye, not an owner label, so these are a reading:

| labelled, above 64 colours | looked at | not pixel art |
|---|---|---|
| medium: true pixel art (all 65) | 65 | 3, 0.046 [0.010, 0.129] |
| medium: pixel art (of 93) | 39 | 15, 0.385 [0.234, 0.554] |
| - of those, 65-256 colours | 22 | 5 |
| - of those, over 256 | 17 | 12 |
| taste: 5 (of 656) | 60 | 0, upper bound 0.060 |
| taste: 4 (of 613) | 40 | 6, 0.150 [0.057, 0.298] |

* **The labels are right and the count is wrong.** What sits above 64 is
  three things that are pixel art: scenes (a sky is a ramp per band - every 5
  looked at is one), fighting-game sprites and sheets whose palettes add up,
  and files the count was not read on the native grid of (8191x8191,
  9600x9600, a 3380x12127 sheet at 63,663 colours whose 95% of pixels are 43).
* **The count is two measurements in one number.** 40 of the 65 true pixel art
  rows above 64 cover 95% of their opaque pixels with 64 colours or fewer; the
  rest of the count is resample and JPEG fringe. Among the 5s only 26 of 60 do,
  so a coverage count is not a gate either - it is a cleaner feature.
* **The non-pixel-art above 64 is in the loose `pixel art` label over 256
  colours** (12 of 17: painted icons, anti-aliased drawings, renders), which
  is the edge the owner already said is fine to lose (2026-09-29).

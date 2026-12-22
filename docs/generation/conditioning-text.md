# Conditioning text


Neither raw JSON nor unstructured free text. **A fixed-order tag prefix, then a
prose caption:**

```
pixel art, side view, 64x64, 8x, 12 colours, dark fantasy | A knight in
plate armour holding a kite shield, facing left, plain background.
```

JSON spends tokens on syntax that a text encoder trained on prose gains nothing
from. Pure free text loses the control handles. **Four of the six prefix
fields exist corpus-wide and two do not:**

| field | source | state |
|---|---|---|
| medium | the gate, and the kind head's `medium:kind` | every row |
| size, scale, colours | `native_w`/`native_h`, `pixel_scale`, `n_colors` | every row |
| perspective | none | **dropped from the prefix.** `attrs` wrote it to 1,991 images before its facet half was paused, and no head on the stored vector names any value but "flat" at a 0.85 lower bound (`docs/measured/attributes.md § 14in`). The captioners are asked for the viewpoint, so it arrives in the prose where it applies |
| style | none | waits on TODO 103: there is no base and no deck for it |

So the example above is the design, and the first build writes `pixel art,
64x64, 8x, 12 colours | ...` until a field clears its bar.

**Three drops, all at training time:**

* **The whole condition, 10%** - prefix and prose together, replaced by the
  empty string. This is CFG's unconditional branch. The per-field drops alone
  do not make one: six fields at 20% leave all six empty on 0.2⁶ = 0.0064% of
  steps, and CFG subtracts a prediction the model has then barely seen.
* **Each prefix field independently, 20%** of the remaining steps. That makes
  every field optional at inference and lets CFG work per-field.
* **The prose, by length rather than on/off.** A user types "a knight", not
  the paragraph `merged` writes, so every length the prompt can arrive at is
  in distribution:

  | Model | tags only | + subject | full paragraph |
  |---|---|---|---|
  | sprite | 30% | 70% | - |
  | scene | 20% | 30% | 50% |

  The sprite model takes no paragraphs, so it never sees the full caption.

**The subject-length text is `nouns.captions(db, ids)`**, not a cut of
`merged`: `qwen3-vl` where it is stored, else the subject head's noun and the
z-ranked nouns read off the stored vector, else `merged`, with which one it
was. On the hand-written subject those are 0.728, 0.696 and 0.609 for the
merge the backlog gets (`docs/measured/captioners.md § 14hu`, `§ 14iu`), and
the noun text exists for every embedded row, so the sprite model does not
wait on `attrs`. The artist's words are a field beside it, never a prefix
(-0.058 in front). The scene model's full paragraph is `qwen3-vl`'s: the
owner's caption cards preferred it alone over the merge, 20 of 28 (§ 14iy), and
`attrs`, which wrote `merged`, is retired. Its invented-content rate (~0.15) is
TODO 140's, and the owner's call.

**Yardstick for the first training run:** it logs the realised empty-condition
rate, and the rate must be 10% ± 1. It also logs the share of each prose
length against the table above.

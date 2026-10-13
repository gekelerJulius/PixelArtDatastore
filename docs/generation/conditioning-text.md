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

  | Model | tags only | + subject | full `merged` |
  |---|---|---|---|
  | sprite | 30% | 70% | - |
  | scene | 20% | 30% | 50% |

  The sprite model takes no paragraphs, so it never sees the full caption. The
  subject is the first sentence of `merged`, which the kind head writes
  (`docs/measured/captioners.md § 14ex`).

**Every length is cut from the reconciled caption**, `captions.model =
'merged'`, never from the raw per-model rows, which lose to the merge. Ranked
the way `attrs` already ranks them, the artist's title outranks every model.

**Yardstick for the first training run:** it logs the realised empty-condition
rate, and the rate must be 10% ± 1. It also logs the share of each prose
length against the table above.

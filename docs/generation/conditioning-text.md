# Conditioning text


Neither raw JSON nor unstructured free text. **A fixed-order tag prefix, then a
prose caption:**

```
pixel art, side view, 64x64, 8x, 12 colours, dark fantasy | A knight in
plate armour holding a kite shield, facing left, plain background.
```

JSON spends tokens on syntax that a text encoder trained on prose gains nothing
from. Pure free text loses the control handles. Every prefix field already
exists: `style` and `perspective` from `attrs`, `native_w`/`native_h`,
`pixel_scale` and `n_colors` from `features`.

**Drop each field independently ~20% of the time during training.** That makes
every field optional at inference and lets CFG work per-field.

Caption source, in the ranking `attrs` already establishes: the artist's title
outranks every model. Use `images.caption` (the reconciled facet), not raw
`captions` rows.

# § 14jg. `aa` and `dither` read colour composited on black, not masked (2026-10-17)

**Masking alpha out of `aa` costs it -0.056 [-0.102, -0.018] AUC; compositing
on black is +0.0088 [-0.0015, +0.0297], and `measure` now does that.** Both
detectors read `convert("RGB")`, which scores the RGB under alpha=0 (junk on
5.5% of live files) and shows a semi-transparent pixel at full strength -
CLAUDE.md's "alpha is not a colour", broken by two stored columns. Entry 148
proposed the mask. It loses because a sprite on transparency anti-aliases
*through alpha*: the edge's blend pixels are the semi-transparent ones, and
the mask throws exactly those away. On a fixed background they become a ramp
`aa` can see, and the junk under alpha=0 becomes the background.

The kill-gate, 2,000 transparent live rows (`probes/aa_dither_alpha.py`; the
recompute equals the stored column on every row), share moving more than 0.01:

| variant | `aa` moved | `dither` moved |
|---|---|---|
| masked (denominator unchanged) | 9.5% | 0.20% |
| masked, per opaque window | 36.9% | 7.2% |
| **on black** | **2.85% [2.2%, 3.7%]** | 0.05% |
| on grey 128 | 4.7% | 0.25% |

The yardstick, paired bootstrap on the owner's `edges` answers, 293
anti-aliased-vs-hard (98 positive, 51 transparent), stored **0.8076**:

| variant | AUC | diff |
|---|---|---|
| masked | 0.7512 | -0.0564 [-0.1023, -0.0182] |
| per opaque | 0.7461 | -0.0615 [-0.1093, -0.0232] |
| **on black** | 0.8164 | **+0.0088 [-0.0015, +0.0297]** |
| on grey | 0.8178 | +0.0102 [-0.0013, +0.0318] |

Adding "soft shading only" to the negatives (383 answers) reads the same:
+0.0090 [-0.0017, +0.0262] on black. The deck was score-ordered (§ 14ap), so
no AUC here is a corpus AUC; the paired difference on the same rows is the
claim. Black over grey because it moves fewer rows for the same AUC. Opaque
files take the old `convert("RGB")` path unchanged, and a transparent one pays
+0.58 ms (0.86 against 0.28, n=400), about 1% of the stage.

`dither` is closed: no variant moves more than 0.25% of rows on the
denominator it was cut on. `aa` passes the 1% gate, so the 2,855,360
transparent rows measured before hold a column that means something slightly
different, and re-measuring them is entry 148 (~15.6 h of the CPU lane). It
buys consistency, not a measured gain.

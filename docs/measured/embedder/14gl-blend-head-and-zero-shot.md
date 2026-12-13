# § 14gl. A blend of the noun head and `pixel_nouns`' zero-shot score, picked on held rows, moves the deck +0.005 [-0.008, +0.020] on the train nouns (2026-10-02)

Entry 112 asked whether the per-noun P(yes) head and `pixel_nouns`' text
prior (§ 14gf) are worth more together than either alone.

**Setup** (`probes/content_distill.py blend`, CPU).
- **Score:** a·z(head logit) + (1-a)·z(cos), where z standardises each noun
  over the 50k labelled rows. That makes SigLIP's scale and bias drop out.
- **Nouns:** the train nouns of `finetune.noun_split` (`split == 2`).
- **Picking a:** on `train_nouns`' held tenth, by macro AUC against
  P(yes) > 0.5. The head for that step was refit on the other nine tenths,
  because `content_distill.npz`'s head saw the held rows.
- **Deck:** read once at the picked a, with the shipped head, as a paired
  bootstrap at seed 0.

```
held macro AUC (1,126 nouns)   a=0 0.9640  a=.25 0.9735  a=.5 0.9734  a=.75 0.9642  a=1 0.9479  -> a=.25

deck, 157 train nouns, 8,128 same-noun pairs
  head          0.875 [0.846, 0.901]
  zero-shot     0.872 [0.844, 0.897]    - head -0.004 [-0.021, +0.015]
  blend a=.25   0.880 [0.854, 0.906]    - head +0.005 [-0.008, +0.020]

split at the median of each noun's positives in the 45k (840)
  <= 840   79 nouns,   113 pairs   head 0.788  zero-shot 0.903  blend 0.876  blend - head +0.088 [-0.016, +0.214]
  >  840   78 nouns, 8,015 pairs   head 0.876  zero-shot 0.871  blend 0.880  blend - head +0.004 [-0.009, +0.018]
```

**Reading.**

- **Not adopted.** The lower bound is under zero. The upper bound, +0.020,
  sits right at the bar these entries act on, so a blend could still be
  worth something. The deck cannot show it.
- **On held rows the blend is a clear win:** +0.026 macro AUC over the head
  alone. That gain does not reach the owner's chips. Held rows are scored
  against the teacher's P(yes), so the blend agrees with the teacher better
  than it agrees with the owner.
- **The rare-noun half is too thin to read.** The deck deals few chips for
  rare nouns, so that half is 113 pairs. Zero-shot leads the head there by
  +0.113 [+0.000, +0.254], which is where a text prior should help. It is
  also a sixtieth of the pairs, so it barely moves the total. Settling it
  would take a deck dealt toward rare nouns, not a refit.

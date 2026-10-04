# § 14gw. One alternating step of a joint image+text run ties `pixel_nouns` on the deck, +0.001 [-0.011, +0.011] against a +0.02 bar, so the joint run is killed (2026-10-04)

Entry 114. The two one-sided runs land at the same deck level. § 14fv moved
the image tower with the text tower frozen, and § 14gf moved the text tower
with the image tower frozen. A joint run would need a 36h re-embed into a
second table, because a tuned image tower costs variant mAP -0.045 and cannot
replace `emb_image`. This section asks one alternating step whether a joint
optimum exists before that is booked: re-run § 14gf's text-tower LoRA against
the image vectors of § 14fv's run 2, `pixel_content2`.

**Run** (`probes/content_distill.py joint`, `finetune.train_nouns(image=...)`,
output `emb_pixel_nouns-pixel_content2`):

* **Recipe:** § 14gf's exactly. Same 44,998 label rows and 5,000 held rows,
  same noun split (1,385 train, 200 selection, 415 test), same 128,000
  caption rows, r16, lr 1e-4, 2,000 steps, the same selection rule.
* **Image side:** both terms read `pixel_content2`'s vectors instead of
  `emb_image`. The 50k label rows and the deck come from `tower()`'s cache.
  The 128k caption rows were embedded for this run at 60 img/s, card at 100%
  and 195W, 36 minutes. The base is `emb_pixel_content2`, whose text tower is
  `emb_pixel`'s (that run trained the vision tower only), so the text side
  starts where § 14gf's did.
* **Time:** 36 min of embedding plus 64 min of training and the gate, 1h40
  of card.

The held-row trail is ahead of § 14gf's at every step, from step 0 on:

```
step   capAUC  tagAUC  held BCE train nouns  selection nouns   (§ 14gf selection)
   0   0.9949  0.9376  0.03038               0.02915            0.03452
 250   0.9946  0.9369  0.01659               0.01785            0.01996
 500   0.9947  0.9373  0.01204               0.01609            0.01662
1000   0.9944  0.9372  0.01031               0.01436  <- kept   0.01508
2000   0.9944  0.9373  0.00978               0.01453            0.01517
```

**Gate:** same-noun pair AUC on the chip deck, zero-shot with
`finetune.NOUN_TEMPLATE`. Each text tower is scored against the image vectors
it was trained on, and all arms are paired by bootstrap over images. The deck
has grown since § 14gf: it is now 25,895 pairs over 514 nouns, against 15,902.
So `pixel_nouns` reads 0.865 here and not 0.854. The paired difference is the
yardstick.

```
                 pixel   pixel_nouns  joint   joint@stored   joint - pixel_nouns        joint@stored - pixel_nouns
all   (25,895)   0.626   0.865        0.865   0.827          +0.001 [-0.011, +0.011]    -0.038 [-0.053, -0.024]
test  ( 7,354)   0.552   0.821        0.822   0.769          +0.001 [-0.025, +0.023]    -0.053 [-0.082, -0.026]
train (12,706)   0.676   0.876        0.883   0.856          +0.008 [-0.001, +0.016]    -0.020 [-0.032, -0.008]
```

(`joint@stored` is the new text tower read against the stored `emb_image`
vectors.)

Three readings:

* **Killed.** The bar was +0.02 with the lower bound above zero. The point
  estimate is +0.001, and the upper bound, +0.011, is about half the bar.
  The full joint run and its 36h re-embed are not booked.
* **The towers adapted to each other and arrived at the same level.** The
  crossed arm loses -0.038 [-0.053, -0.024], so the new text tower is
  specific to `pixel_content2`'s vectors. Paired with them, it lands exactly
  where § 14gf's tower lands on the stored vectors. Moving either side, or
  both, leaves the deck at the same number.
* **Held BCE is not the deck, a third time.** Selection BCE beat § 14gf's by
  4.8% (0.01436 against 0.01508) and the deck did not move. That is the
  pattern of both § 14fv runs. Lower BCE against qwen3-vl's P(yes) on the
  label rows does not transfer to the owner's chip answers. It agrees with
  § 14gg: there is no sign that the gap lives in the vector.

**Nothing deployed moves.** `emb_pixel_nouns-pixel_content2` stays in `STORE`
under its own name, as `emb_pixel_content` did, and `pad search` keeps
`pixel_nouns`.

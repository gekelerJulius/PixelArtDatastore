# 14fe. A nonlinear caption head predicts better and retrieves no better (2026-09-28)

§ 14fd ruled out a *linear* content span of `emb_image`, but its learning
curve was flat, which bounds linear capacity and not the pairs. TODO 105 asked
the nonlinear question on the same pairs. An MLP f: `emb_image` -> the
stripped `merged` caption's text vector is scored as an embedding in its own
right, since it has no span to keep. **The MLP does predict the caption better
than the ridge: +0.016 held-out cos, 10% of the signal above the floor. That
buys nothing on retrieval.** No head, alone or blended, beats the stored
vector on KnownWorld or neighbour material, and the shuffled-target head ties
every one of them. Entry 105 is ruled out.

Scripts: `probes/content_head.py` (fit) and `probes/content_eval.py head` (the
same four reads as § 14fd). Logs: `logs/pad-job-content-head.log` and
`logs/pad-job-content-eval-head.log`; the first 60-epoch fit is in
`-content-head-60ep.log`.

## The fit

* **The same pairs as § 14fd**: its strip, its md5 split with the 50,000-row
  tail held out, and its cached text vectors. Unweighted only (owner,
  2026-09-28), because the agreement arm tied the unweighted one there.
* **Training leaves out every scored image**: the KnownWorld sprites, § 14ed's
  eval families, the `human_medium` labels, the opus subjects, and the whole
  neighbour pool (`mod(id, 8) = 0`). That is 28,416 rows, leaving 191,416. A
  head that had memorised a pool image's caption would otherwise score it as
  retrieval.
* **Heads**: MLPs with 1 and 2 hidden layers (width 2048, GELU, dropout 0.1)
  plus a linear skip, so the class contains the ridge. They are trained with
  cosine loss and AdamW, and early-stopped on the last 10% of the fit half.
  The first cap of 60 epochs stopped both heads while they were still
  climbing (mlp1 +0.0045 on the ridge), so the cap was raised to 300. mlp1
  then stopped itself at epoch 200 and mlp2 at 141.

Held-out cos(prediction, caption vector), paired over 50,000 images:

| head | cos | on the ridge |
|---|---|---|
| ridge (refit on the same 191k) | 0.7275 | |
| mlp1 | **0.7435** | +0.0160 [+0.0157,+0.0162] |
| mlp2 | 0.7361 | +0.0086 [+0.0083,+0.0089] |
| mlp1, shuffled targets | 0.5674 | the floor |

Gate 1 passes. The extra depth fits worse, so the gain is not a capacity
story that keeps going.

## The reads

Each head is read two ways. **alone** retrieves in the centred prediction
`unit(f(X) - ȳ)`. The mean caption vector ȳ is the floor, identical for every
image, and would otherwise compress every cosine. **+α** retrieves in
`unit(X + α·unit(f(X) - ȳ))`, for α in {0.5, 1, 2}. The ridge row is its
prediction `X Wᵀ`, which § 14fd never scored as an embedding.

**KnownWorld cat@1**, 105 sprites, stored 0.8476. Every head arm is between
-0.076 and 0.000. The widest upper bound is **+0.029** (ridge +0.5, mlp2 +1).
The shuffled head's blends score +0.0095, so even the control ranks above the
real heads.

**§ 14ee neighbour material ("any")**, 365 opus subjects against a
768,192-image pool, stored 0.4658:

| arm | alone | +0.5 | +1 | +2 |
|---|---|---|---|---|
| ridge | +0.011 [-0.030,+0.052] | +0.008 | +0.011 | +0.022 [-0.014,+0.060] |
| mlp1 | -0.044 [-0.088,+0.000] | +0.000 | +0.003 [-0.033,+0.038] | +0.000 [-0.041,+0.041] |
| mlp2 | -0.058 [-0.101,-0.011] | +0.000 | -0.019 | -0.025 |
| shuffled | +0.019 [-0.014,+0.055] | +0.008 | +0.008 | +0.014 [+0.000,+0.033] |

**Recolour cat@1**, 20,129 images, stored 0.6994. The heads recover part of
what dropping colour does: ridge alone +0.114, mlp1 alone +0.103, mlp2 +0.094,
shuffled +0.007. The predicted caption has no colour words in it, so a
recolour family lands together. Here too the MLPs are *below* the ridge.

**Kind head**, 1,925 labels, stored 0.719. Every head arm falls, and the MLP
alone falls to 0.11, below the 0.143 chance line. The prediction is in text
space, where the image head's weights mean nothing, so this read is only a
check that the medium signal is gone.

## What the null bounds

The probe is not blind, because the same arms move recolour by +0.10 and the
kind head by 0.6. The MLP arms exclude a gain over the stored vector of more
than **+0.029 KnownWorld cat@1 (3.4% of the 0.85 base) and +0.041 neighbour
material (8.8% of 0.47)**. For the ridge's own prediction the neighbour bound
is +0.060 (13%). The effect that would have mattered is § 14ed's +0.28 on
recolour. The widest bound is a fifth of that, and every point estimate sits
inside the shuffled head's.

Better held-out cos and worse retrieval is not a contradiction. The likeliest
reading, which was not measured, is that the MLP's +0.016 is the caption
vector's own structure: the frequent nouns and the phrasing `merged`
prefers, which the regression rewards and retrieval does not need. Whatever
it is, it is not the subject that the neighbour texts and the KnownWorld
classes name.

## Consequences

* Entry 105 is ruled out, and together with § 14fd the content question for
  `emb_image` is closed. Neither a linear span nor a nonlinear head of the
  pooled image vector names a sprite's subject better than the vector
  already does. Content for the generator comes from text, entry 101's noun
  heads on the caption itself.
* The caption head is still a way to give colour-free subject text to an
  uncaptioned image: it is +0.10 on recolour. But the predicted text is a
  worse neighbour key than the image, so it is no substitute for running the
  captioner, and nothing asks for it.
* What was not tried: per-patch features, a fine-tuned tower (entry 78) and a
  contrastive rather than regression objective. All three need more than
  the pooled vector, which is what this entry was about.

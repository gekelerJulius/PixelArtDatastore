# § 14gf. A text tower tuned on qwen3-vl's P(yes) scores nouns it never trained on at 0.804 zero-shot, +0.258 over `pixel`'s and within -0.025 [-0.061, +0.010] of a head fit on them (2026-10-02)

Entry 110. § 14fv closed the image-vector route: two image-tower LoRAs on
the noun labels were flat on entry 101's deck. A head over the stored vector
scores only the nouns it was fit on. For any other noun, the only scorer is
zero-shot cosine to the text vector of "pixel art of a <noun>", which read
0.630 on the deck. This run tunes the other tower. The image tower stays frozen,
so the stored `emb_image` vectors are the image side as they stand. Nothing is
re-embedded.

**Run** (`finetune.train_nouns`, `probes/content_distill.py textnouns`,
output `emb_pixel_nouns`, registry name `pixel_nouns`):

* **Base:** `emb_pixel`. Its image tower is bit-identical to siglip2's.
* **Model:** a LoRA (r16, lr 1e-4) on the text tower's attention projections.
* **Noun term:** BCE of sigmoid(s·cos(stored image, text(template(noun))) + b)
  against P(yes). Each step takes 512 of the 44,998 labelled rows and 256 of
  the train nouns. s and b are trained, warm-started at 81.4 and -13.02.
* **Caption term:** SigLIP's sigmoid loss on 64 caption rows a step against
  their stored vectors, 128k rows in all. It is the leash, weighted to equal
  the noun term on the first batch (0.065).
* **Noun split** (`finetune.noun_split`, md5 of the noun): 1,385 train,
  200 selection, and **415 test nouns that were never a target**. Test nouns
  still occur inside caption texts, as any word outside the vocabulary would.
* **Checkpoint:** selected on held-row BCE over the selection nouns, never
  on the deck. Tag AUC is a floor at step 0 minus 0.01.
* **Time:** 2,000 steps at 1.9 s plus validation is 64 minutes of card. The
  gate adds 2.

```
step   capAUC  tagAUC  held BCE train nouns  selection nouns
   0   0.9958  0.9311  0.03551               0.03452
 250   0.9956  0.9326  0.01886               0.01996
 500   0.9953  0.9321  0.01319               0.01662
1000   0.9952  0.9306  0.01106               0.01508
1250   0.9952  0.9306  0.01071               0.01504   <- kept
1500   0.9952  0.9304  0.01053               0.01531
2000   0.9952  0.9306  0.01043               0.01517
```

The selection nouns never got a gradient, and their BCE fell 56%. The trained
nouns fell 70%. Caption and tag AUC did not move.

**Gate:** same-noun pair AUC on the chip deck, scored zero-shot on the stored
vectors with the same template. Each tuned arm is paired against `pixel`'s and
siglip2's text towers, and against the linear P(yes) head (`content_distill.npz`
`vlm`), which was fit on every one of the 2,000 nouns. Intervals are paired
bootstraps over images.

```
                 siglip2  pixel   pixel_nouns  head    nouns - pixel           nouns - head
all   (15,902)   0.620    0.620   0.854        0.841   +0.233 [+0.194, +0.277]  +0.013 [-0.005, +0.032]
test  ( 4,475)   0.530    0.546   0.804        0.828   +0.258 [+0.194, +0.333]  -0.025 [-0.061, +0.010]
train ( 8,128)   0.671    0.680   0.872        0.875   +0.191 [+0.148, +0.233]  -0.004 [-0.021, +0.016]
```

(56 test nouns and 157 train nouns appear on the deck.)

Three readings:

* **Open vocabulary works.** On nouns the run never trained on, zero-shot
  goes from 0.546 to 0.804. The pre-tuned towers are near chance there,
  because the test nouns are the vocabulary's rarer ones.
* **It nearly matches a head.** On test nouns, a text vector the head never
  saw comes within -0.025, and at worst -0.061, of a head fit on that noun's
  labels. On train nouns it ties the head. So the text tower does what 2,000
  per-noun heads do, and it also reaches nouns no head has.
* **Neither reaches the teacher.** Overall it is 0.854, which is the heads'
  level. The 0.035 gap to qwen3-vl's 0.889 is unchanged: this run moves where
  the content is read from, not how much the stored vector holds.

**Cost to use it:** none per image. A noun query is one text forward against
the stored vectors, as `embed.search` already does. `emb_pixel_nouns` is a
separate name from `pixel`, which `align` reads, so nothing deployed moves.
Whether to point `search` or the content tags at it is the owner's call.

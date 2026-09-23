## 84. Tell the captioner the medium instead of asking it to find one

* **Status quo** - the caption prompt asks for a description and the model
  spends its opening on the medium ("a pixel art sprite of ..."), which is
  true of every image in the corpus and therefore carries no information. The
  medium head already knows the answer: **0.774 on 7 kinds against a 0.143
  chance line** from the stored vector alone (§ 14ec), no card, no call.
* **Improvement** - put the head's answer into the prompt as a *given* rather
  than a question ("this is a rendered 3D model shown at low resolution;
  describe what it depicts"). This is the training-free half of entry 79 and
  the honest test of its premise - entry 79 claims prompting "moves the phrase,
  not the budget", and that claim has never been measured. If a given is enough,
  79's prefix-tuning is not worth its hours; if it is not, 79 has its
  justification in a number instead of an argument.
* **Yardstick** - **subj@12 on the hand-written subjects and the share of
  captions whose opening noun phrase is a medium word**, paired over images,
  both arms captioned in the same run. Note the trap: `PROMPT` is itself a
  measured artefact - subject-first wording moved subject accuracy 0.32 -> 0.40
  for qwen3-vl - so the arms must differ *only* by the inserted given, and no
  stored caption can be used as the baseline (`probes/ternary_conf.py:26`).
  Also worth scoring where the head is wrong: a confidently wrong given is a
  failure mode a question does not have, and the 0.774 says it happens on one
  image in four.
* **Code ready** - **partial**. The head, the eval set and the scorer exist;
  a prompt arm that takes a per-image insert does not, and it is an hour.
* **Time** - an hour of work plus one captioning pass over the eval set
  (~800 images, minutes of card).

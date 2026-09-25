## 84. Tell the captioner the medium instead of asking it to find one

**Done 2026-09-25 (§ 14ex).** Shipped in `caption.prompt_for`: the given cuts
non-pixel images captioned as pixel art 0.805 -> 0.249, at 0.242 on the pixel
art the head misreads, which only fires below P(pixel art) 0.5 where the
uniform cards are 8 of 9 not pixel art. The "do not name it" arm freed the
opening and bought no subject, -0.014 [-0.044, +0.017].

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
* **Code ready** - **nearly**. The per-image insert exists since § 14ew:
  `caption.prompt_for` builds each row's prompt and `probes/caption_facts.py`
  runs paired arms of it on the eval set. What is missing is one arm that reads
  the head's answer. Note that the eval set has only 365 live labelled
  subjects, and nearly all of them are pixel art, so the given is almost always
  "pixel art" there. It needs the labelled non-pixel rows (`human_medium`) to
  say anything.
* **Time** - half an hour of work plus ~4 minutes of card per arm.

## 119. Parts, named by their neighbours, then a palette-native segmenter

* **Status quo** — no part (head, hand, weapon) has a location anywhere in
  the store: the taggers and the noun deck say a head *is there*, not where.
  Three grounding models were measured and lost, on a different question
  (does noun X exist): SAM3's mask area AUC 0.557 and blind below 32px
  (§ 14n), LocateAnything 0.5025 (the ledger). `variants.parts` gives exact
  *unnamed* parts on recolour families and is stored nowhere.
* **Improvement** — the owner's idea (2026-10-04): the corpus already holds
  images that *are* a head, a sword, a hand. So a part crop, embedded alone
  with SigLIP2, can be named by the common nouns of its nearest neighbours in
  `emb_image` (`idx_emb_image_hnsw`, no matrix load). Kill-gate: ~300 part
  crops from `variants.parts` (alpha-masked, one fixed backdrop, integer
  NEAREST up), named three ways - neighbours' nouns, SigLIP2 zero-shot over
  the same noun vocabulary, and the whole image's own nouns as the prior -
  and a person scores each top noun. Yardstick: neighbour-naming beats both
  by more than its CI (`util.ci`), on the non-circular subset where the
  whole image's nouns do not already contain the answer. If it holds, the
  free data names parts, and the model is a teacher-free distillation:
  input the palette index map plus the palette's RGB table on the native
  grid (4,730,712 live images have <= 32 colours, 60%), masks as unions of
  flat-colour regions, text through SigLIP2's tower (open vocabulary, the
  owner's choice), trained on alpha sprites + their nouns, sprites pasted on
  backdrops for instances, recolour groupings, and the neighbour-named parts.
* **Code ready** — no. `variants.parts`, `caption.prepare`, the HNSW index
  and `content_tags` exist; the crop + name probe and its deck do not.
* **Time** — ~3h for the probe (embedding 300 crops is ~5 min on the spare
  CPU cores at 55.9 img/min, § 14b), ~300 cards. The model is days and
  waits on the gate.

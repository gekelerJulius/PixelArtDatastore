# Learnings: critics and rewards

[index](../learnings.md) · previous: [sampling](4-sampling.md)

- **16. A critic's input gradient is not a direction toward the data.** 86% of it is finer than 4x4, and its alignment
  with the data direction is 0.000. Every route along it failed. [the-wall](../the-wall.md)
- **17. Use a critic's verdict, not its gradient, and rank with the strongest whole-image critic.** Best-of-16
  selection gave SigLIP -0.045. A critic shown A's links alone (AUC 0.79) picked best-of-8 draws 1.0 DINO worse
  than no pick, while the RGB critic (AUC 0.93) gained 0.3 DINO and 0.4 CLIP on the same draws. Use an oracle
  pick to see how much choosing can buy. Feeding the picks back in compounds their artefacts (RAFT); the owner
  (2026-12-10): tried several times, the pick worked and writing it in never did. (This rule absorbs 58.)
  [the-wall](../the-wall.md),
  [28](../palette-index/coarse-to-fine/8-any-vs-raster/28-which-critic-ranks.md),
  [todo/189](../../../todo/189-snap-aware-critic-training.md)
- **18. Keep the judges out of the reward's feature space.** A reward fitted on SigLIP or DINO is gamed in exactly the
  space the bench reads. [rereading](../rereading-the-last-results.md)
- **19. Live critics above 0.8 freeze, and the generator never catches them.** DUO's heads were bit-identical across
  hours. [student-duo](../student-duo.md)
- **57. Train against a critic only with a brake, a critic that keeps learning, and no free pixel.** The adversarial
  runs that worked (DDO round 1 and DUO on Iris, DUO sduo4) had all three: a LoRA or a tenth of the LR, a critic
  refit each step or the model's own likelihood ratio, and a smooth output. Every failure lacked one: full LR
  collapsed (sduo1-3), a frozen or blind critic moved nothing (ADT, padv1), and free cells speckled (the renderer,
  G10). A critic only polishes what it reaches: DUO fixed texture and left layout alone.
  GRPO on A's whole draws, with a ConvNeXt critic refit every update, did the same over 133 updates. The pixel judge,
  which is not in the reward, agreed with it (0.738 to 0.664), while DINO slipped 0.2 and link share drifted.
  [27](../palette-index/coarse-to-fine/8-any-vs-raster/27-adversarial-attempts-reviewed.md),
  [33](../palette-index/coarse-to-fine/8-any-vs-raster/33-on-policy-reads-and-the-coarse-code.md)
- **59. DDO is the adversarial form that fits a categorical model with whole-region outputs.** B fine-tuned for 30 min
  on its own likelihood ratio against a frozen copy (tau 0.1, LR 1e-5) read DINO -0.34 and CLIP -0.22 on the
  chain over four seeds, with every judge better and no draw cost. A round is spent after about 30 min, whatever
  the pool size. On A, which has free cells, DDO shifted the link rate (DINO +2.6), and holding the one-step rate
  did not bind the drawn rate.
  [28](../palette-index/coarse-to-fine/8-any-vs-raster/28-which-critic-ranks.md),
  [30](../palette-index/coarse-to-fine/8-any-vs-raster/30-best-of-k-and-b-s-colours.md)

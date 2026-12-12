# The student's training recipe, reviewed before the 48-hour corpus run (2026-10-24)

The corpus pretrain (`probes/student.py`, shape C, 94M, DATA=corpus, 1.12M images, TRAIN_S 172800) was about to
spend two days of the card. Before that, every part of the recipe was checked against three things: what the
medium needs (CLAUDE.md's "Pixel art is not a photo"), what we have measured, and the papers, each read from its
PDF (papers/README.md). Six things changed. The rest held, and the reason it held is written down here, so the next
review does not re-argue it.

One file per section:

1. [What the corpus is, measured](student-recipe-review/01-what-the-corpus-is-measured.md)
2. [What changed](student-recipe-review/02-what-changed.md)
3. [What was checked and kept](student-recipe-review/03-what-was-checked-and-kept.md)
4. [Pictures past 512 px (added the same day)](student-recipe-review/04-pictures-past-512-px-added-the-same-day.md)
5. [What to watch in the run](student-recipe-review/05-what-to-watch-in-the-run.md)
6. [The first bench, at the swap (2026-10-24)](student-recipe-review/06-the-first-bench-at-the-swap-2026-10-24.md)
7. [Throughput, checked in the run (2026-10-25)](student-recipe-review/07-throughput-checked-in-the-run-2026-10-25.md)
8. [The 8-hour bench, and REPA's switch-off reversed
   (2026-10-25)](student-recipe-review/08-the-8-hour-bench-and-repa-s-switch-off-reversed-20.md)
9. [Why 15 h was worse than 8 h, and the recipe that fixes it
   (2026-10-25)](student-recipe-review/09-why-15-h-was-worse-than-8-h-and-the-recipe-that-fi.md)
10. [A metric during training, and a cheaper release
    (2026-10-25)](student-recipe-review/10-a-metric-during-training-and-a-cheaper-release-202.md)
11. [Restarts with a falling peak, and WSD-S adopted
    (2026-10-25)](student-recipe-review/11-restarts-with-a-falling-peak-and-wsd-s-adopted-202.md)
12. [Guidance scale and noise-split sampling are not a lever
    (2026-10-25)](student-recipe-review/12-guidance-scale-and-noise-split-sampling-are-not-a.md)
13. [The 1 h gate: a 1,800 s release is enough, and the trunk has stalled at 2e-4
    (2026-10-25)](student-recipe-review/13-the-1-h-gate-a-1-800-s-release-is-enough-and-the-t.md)
14. [WSD-S cycle 1 at 2e-4: no gain on scenes, a gain on the owner's taste
    (2026-10-25)](student-recipe-review/14-wsd-s-cycle-1-at-2e-4-no-gain-on-scenes-a-gain-on.md)
15. [The deploy palette finish is now worth 0.15 of pixel_ens, and SigLIP is the whole gap
    (2026-10-25)](student-recipe-review/15-the-deploy-palette-finish-is-now-worth-0-15-of-pix.md)
16. [WSD-S cycle 2 at 1e-4: a tie again, so the trunk has stalled on the bench
    (2026-10-26)](student-recipe-review/16-wsd-s-cycle-2-at-1e-4-a-tie-again-so-the-trunk-has.md)
17. [Autoguidance on g15_r: no arm helps SigLIP, which is what it was for
    (2026-10-26)](student-recipe-review/17-autoguidance-on-g15-r-no-arm-helps-siglip-which-is.md)
18. [The palette finish's Potts weight, refitted to the student's speckle
    (2026-10-26)](student-recipe-review/18-the-palette-finish-s-potts-weight-refitted-to-the.md)
19. [ADT-style adversarial post-training: two collapses, both from the critic's heads
    (2026-10-26)](student-recipe-review/19-adt-style-adversarial-post-training-two-collapses.md)
20. [DMD2 with Iris as the real score: it moves the samples, toward Iris's saturation
    (2026-10-26)](student-recipe-review/20-dmd2-with-iris-as-the-real-score-it-moves-the-samp.md)
21. [The trunk never stalled: the SigLIP probe was saturated
    (2026-10-26)](student-recipe-review/21-the-trunk-never-stalled-the-siglip-probe-was-satur.md)
22. [The train loop audited, and the bench read whole
    (2026-10-26)](student-recipe-review/22-the-train-loop-audited-and-the-bench-read-whole-20.md)

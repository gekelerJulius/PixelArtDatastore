# Where A's gap is: not B, not the step count

previous: [An autoregressive scene prior, two stages, and the chain read's noise](25-an-autoregressive-prior.md) ·
[index](../8-any-vs-raster.md)

The chain (A hold1 best, B coolb1 best, revise 0.3) reads DINO about 5.9 on the real plans, B alone on the real links
about 2.6, and new real scenes against the bench about 3.6-4.0. Part 24's region oracle (rgo1) showed B colours A's
regions better than the real image's own region colours would, so the gap is A's layout. This part asks where in A.

## More steps do not fix it (steps1)

If A's errors were links committed together in one step that disagree (the factorisation of a parallel draw), more
steps would close the gap: an old A gained 2.6 DINO from 512 to 1024 steps (part 13). Here hold1 is drawn at 1024 and
2048 steps, everything else as deployed, on four seeds (`scratchpad/queue_steps1.sh`, `queue_steps1b.sh`). The 512
row is hold1's own four-seed read.

| A steps | DINO FD (seeds 0 / 100 / 200 / 300) | mean DINO | CLIP FD | struct AUC | stat_gap | link share |
|---|---|---|---|---|---|---|
| 512 | 5.28 / 5.99 / 6.40 / 6.04 | 5.93 | 2.58 | 0.628 | 0.186 | 0.727 |
| 1024 | 5.72 / 5.61 / 5.76 / 6.17 | 5.81 | 2.62 | 0.643 | 0.173 | 0.735 |
| 2048 | 5.55 / 6.17 / 5.52 / 5.73 | 5.74 | 2.69 | 0.663 | 0.198 | 0.737 |

- **A tie, with a trade.** 2048 against 512 is -0.19 DINO on the mean (paired +0.27, +0.18, -0.88, -0.31), inside
  the one-seed noise of about 0.5, while CLIP FD is 0.11 worse and struct AUC 0.035 worse. Four times the draw buys
  nothing a critic agrees on. The sheets at 512 and 2048 show the same layouts and the same garish split regions.
- **A's layout gap is A's conditional, not its sampler.** The old A's step gain is gone: revision (part 23) and the
  sq schedule already took the parallel-commit error. More steps, particles that only re-sample, and draw-order
  tweaks are not where the remaining 2-3 DINO is. Distillation to fewer steps (TODO 206) loses nothing by this read.
- More steps join slightly more (link share 0.727 to 0.737 against the reals' 0.722): A's over-joining bias
  accumulates with more chances to commit, which fits struct AUC rising with steps.
- Lower held BCE did not buy DINO either: hold1's last.pt (bce50 0.0563) reads 6.14 on four seeds against its best.pt
  (0.0566) at 5.93, and det1's lower BCE tied. What A gets wrong is not weighted much by the per-link loss.

## The ladder: where in A's draw the error sits (ladder2, ladder3)

A draws its links in sq order. If most of the gap came from A's first commits (the coarse layout), giving A those
first commits from the real image would close most of it; an even spread says the error is everywhere in the order.
`a.keep` hands A the real values of its first commits (keep k is about k² of the links under sq). ladder2's keep
skipped A's first passes, so A began without its carried map; ladder3 adds `a.keep_pass`, where A runs every pass
and the early commits take the real values (`scratchpad/queue_ladder3.sh`, `queue_ladder0.sh`). Seeds 0 / 100.

| real links given | ladder2 DINO | ladder3 DINO | CLIP FD | struct AUC | stroke AUC | pixel AUC | lone px |
|---|---|---|---|---|---|---|---|
| none (ladder0) | | 5.87 | 2.66 | 0.635 | 0.619 | 0.620 | 0.0595 |
| ~10% | 7.25 | 7.07 | 2.42 | 0.627 | 0.481 | 0.723 | 0.0556 |
| ~30% | 4.69 | 4.74 | 1.57 | 0.559 | 0.428 | 0.599 | 0.0554 |
| ~50% | 3.45 | 3.37 | 1.20 | 0.528 | 0.382 | 0.572 | 0.0547 |

- **The error is spread through the order.** From 10% to 50% each slice of real links closes about the same share of
  DINO; no early stage holds most of the gap. So no early-layout lever (a coarse pass, a better first step) would
  close it alone, and the sampler-order reading of steps1 holds.
- **A few real links read worse than none on DINO and pixel AUC**, and better on CLIP, stroke and lone px. The carried
  map was not the cause (ladder3 ties ladder2). A likely reason, unchecked: A's map holds its own belief while 10% of
  its commits disagree with it, a mix A never trained on. It does not bear on the deploy draw, so it is left.
- 50% of the real links still reads 3.4, near new real scenes (3.6-4.0) but above B's 2.6 on all of them: the rest of
  the gap is in the other half of the links, as spread as the first.

## Why a critic, and why its verdict (2026-11-24)

Every A gain so far came from the sampler (sq, the carried map, revision, the cooldown), and every change to A's
training tied: its per-link BCE is calibrated and flat, while what the judges catch is sample-level (region shapes,
where specks sit). Likelihood spreads mass over about 4,000 links a window and does not weigh how they combine. An
optimal real-or-drawn critic's logit is log p_data / p_A, so p_A times exp(logit) is the data: keeping the draw the
critic finds most real is exact tilting in the limit, and an RL fine-tune of A on that verdict, held near hold1, is
its amortised form (TODO 210). A critic that only ranks should be as strong as it can be; the weak-critic guard
(learning 19) is for training against its gradient.

## pick1: best of 8 by an RGB critic

`probes/palette/critic_pick.py` (`scratchpad/queue_pick1.sh`): a ConvNeXt-T (as `judges.pixel_auc`) learns 2,048
training windows' reals against one chain draw each, kept at its best of 16 held AUC reads (0.926 at step 3000). The
chain then draws each bench window 8 times (seeds 0-700); the judges read the critic's pick, its worst, and draw 0.

| arm | DINO FD | CLIP FD | struct AUC | stroke AUC | stat_gap | colour AUC | pixel AUC |
|---|---|---|---|---|---|---|---|
| draw 0 (control) | 5.79 | 2.38 | 0.624 | 0.609 | 0.252 | 0.658 | 0.588 |
| critic's pick | 5.78 | 2.41 | 0.593 | 0.617 | 0.145 | 0.610 | 0.545 |
| critic's worst | 6.53 | 2.78 | 0.664 | 0.672 | 0.272 | 0.673 | 0.747 |

- **The critic generalises and ranks** (bench AUC 0.905): its worst is worse on every judge.
- **Its pick ties DINO and CLIP** and wins struct, stat_gap and colour AUC. A full-image critic ranks on colour, B's
  output, which is easiest to see; A's layout, where DINO's gap is, barely moves. The colour gap it finds is real all
  the same: the goal is every judge, and B on the real links still reads DINO 2.6 with busy windows caught.
- The rule set before the run (pick at least 0.5 DINO under draw 0, CLIP and struct no worse) is not met.

## pick2 and pick3: which model the verdict can fix

pick2 caches the draws and reads two critics on them: one shown A's links alone (right, down, the diagonals' mean as
RGB), so it can rank only layout, and pick1's RGB critic again. An oracle arm picks each window's draw nearest its own
real in the DINO judge's space; it reads the real, so it is the ceiling of selection among 8, not a result. pick3
gives B the real links (`REAL_LINKS=1`) and ranks B's colourings alone.

| outcome | reading | next |
|---|---|---|
| links pick ≥ 0.5 DINO under draw 0 | a layout verdict sees A's error | RL fine-tune of A on it (TODO 210 arm 2) |
| oracle gains, links pick does not | better draws exist; the critic cannot find them | a better layout critic first |
| oracle barely moves | the 8 draws share the error | selection is closed; A's conditional or inputs |
| pick3's pick wins stat_gap / colour | B has its own fixable gap | RL fine-tune of B: B is small and fast |

Ideas held for later: draft particles that pick midway (TODO 207 arm 4, owner's call on draw time); a FUDGE-style
critic on partial draws that tilts each step; best-of-k itself at deploy if the time budget allows; a critic on frozen
features outside the judges (SigLIP2) if the pixel critics plateau.

next: [Every adversarial attempt, and what carries to A and B](27-adversarial-attempts-reviewed.md)

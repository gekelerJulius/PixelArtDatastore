# 209. A and the scene prior together: shared features, one model, or an AR A

* **Status quo** - The prior commits a plan once; A reads only its codes, then draws links over 512 steps. A gets
  DINO FD about 5.3-6 on real plans and about 6.9 on the prior's, so the prior's share of the gap is about 1-1.5. A
  leans on a committed plan, but it was trained that way, so whether one model could do both better is untested (owner,
  2026-11-23).
* **Improvement** - A draws better from what the prior knows. Yardstick: the chain read (`probes/palette/e2e_read.py`)
  on four seeds, at least 0.2 DINO FD better, CLIP FD and struct AUC no worse, draw time per image no worse than 10%.
* **Code ready** - arm 1 built and closed: `pad/gen/prior.py` (`ar_feats`), `train.pfeat`, `arch.pf`.
* **Time** - arm 1 about 2 h of code and a 75-min A fork plus reads.

Wait for [208](208-scene-prior-on-model.md) to settle the prior first. Ranked arms:

1. Done: **A reads the prior's per-cell hidden states** (pfa1, part 25): a hold1 fork with arp3's states through a
   zero-start layer, 75 min. Deploy chain against hold1 on six paired seeds: DINO +0.42 (CI -0.14 to +0.99), worse on
   5 of 6; struct AUC +0.020 (CI +0.008 to +0.032), worse on all six; A joins more (link share 0.74). Closed: what the
   prior knows beyond its codes does not help A, so the split stands.
2. **One model for plan and links** (owner idea, 2026-11-23): shared weights, the plan committed first inside it. The
   synergy is that A learns which layouts it can draw and the prior learns objects. Against it: plan-first is what
   works (no plan reads 16-17), anything added to A costs 512 steps (the 1 min/image budget), and a joint model trained
   on real plans still draws on its own, so the exposure gap stays. A bigger architecture change: heads-up to the owner
   first.
3. Done: **A's own draw is on-model** (aon, `probes/palette/a_onmodel.py`, four seeds). A hold1's link BCE on its own
   draws (real plan, revise 0.3) against the real links: +0.0017 at 10% hidden, +0.0007 at 50% (real 0.050, sd 0.0018),
   and -0.047 at 90% (real 0.288, sd 0.006). Locally its draws read as real ones; with little known they are 16% more
   predictable than real layouts, too regular rather than drifting (revision flips links A doubts, and A over-joins,
   learnings 50). No gap that an AR A would close, so none goes to the owner.

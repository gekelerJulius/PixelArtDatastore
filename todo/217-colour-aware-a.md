# 217. A that reads provisional colours: shape and colour drawn together

Owner's idea (2026-12-10): links first, colours second throws away what colour tells about shape. In a busy
forest, green against brown says leaf or trunk, and an outline is a colour role (a dark 1 px region), which A draws
without knowing it. Worked through in
[part 34](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md).

* **Status quo** - A commits every border while it marginalises over what the regions are, and B infers that again
  from the finished shapes. Merge on is the one-way form of the idea: B may give touching regions one colour, which
  deletes A's cuts where colour disagrees, and it was worth about 1.1 DINO. What is left: struct 0.647, stroke 0.626,
  dino_probe 0.83, stat_gap 0.256 (B 0.3 chain). DINO, 3.87, already sits at the real-vs-real floor (3.6-4.0), so
  the judges for this line are the per-image ones.
  * Against, weakly: pal1 (A given the window's palette as a set) lost +0.28; A given the real window blurred
    moved DINO -0.97 and left the pixel critic flat (rule 67).
* **Improvement** - Colours stay provisional, and B revises them as the regions grow.
  1. **acol1**: hold1 forked with `arch.fcol`, a zero-start conv on (Oklab, shown) of the fragments its known joins
     form. Training shows the real colour on fragments of 4+ pixels, in half the windows, with up to 30% of the
     fragments swapped to a colour drawn by the window's shares, as B's guesses will be wrong. 2 h at 1e-4, rp 3.
  2. **Oracle** (`a.fcol=real`): acol1 reading the real colours of its own draw's fragments. The ceiling of the idea.
  3. **Joint draw** (`a.fcol=b`): every 32 A steps, B colours the fragments of A's draw so far (8 steps, T 0.3, merge
     on, every uncommitted link a cut, as `train.cut` taught it), and A reads them. B's final pass is unchanged.
  4. **Yardstick**: seeds 100-400 paired against B 0.3 alone (btemp03) and against acol1 with `a.fcol=off` (the fork's
     own effect); zctl1 last at B 0.3 is the 2 h training-on control. Kill: the oracle under 0.3 DINO with no struct
     or stroke gain. Win: the joint draw ahead on DINO with struct and stroke no worse, then held out on 500-800.
  5. **If it wins**: train A on B's own provisional colours (on-policy, rule 13); then the one-net form, a pixel
     pointer model (join a neighbour's region, or a new one with a colour), with separate temperatures for the join
     and for the colour (rule 74), and region colours revisable at every step.
* **Results (acol, 2026-12-10)** - seeds 100-400 against hold1 at B 0.3 (3.874, 143 regions): acol1 with colours
  off 3.90 (a tie), the oracle 3.74, the joint draw 3.70; joint against colours off -0.20 ± 0.09 (1/4), regions 149
  against 144, struct 0.632 and stat_gap 0.224 better. zctl1 (2 h on, no colours) 4.00. **Held out (500-800) the
  joint draw ties hold1**: 3.81 against 3.85 (-0.04 ± 0.08, 2/4), regions 145.9 against 147.4. Colours off held out
  (acol58) reads 3.71 (-0.14 ± 0.10, 1/4), so joint against off is -0.20 on 100-400 and +0.11 on 500-800: no
  colour effect beyond seed noise (pooled about -0.05 ± 0.1). By arm 4's own kill line the oracle fails (-0.16 against
  off, struct 0.643 / stroke 0.628 / dino_probe 0.843 against 0.641 / 0.632 / 0.838). Colour on fragments moves
  nothing measurable; the
  fragments arrive after the first commits have
  fixed the layout (rule 70), which is the case for the colour-belief map (arm 5).
* **Code ready** - `nets.frags`, `frag_in`, `frag_real`, `Arch.fcol`; `ADraw.fcol`, `fcol_every`, `fcol_smin`,
  `fcol_temp`, `fcol_steps`; `train.fcol_smin`, `fcol_swap`, `fcol_show`. `scratchpad/queue_acol.sh`.
* **Time** - 2 h training and about 2 h of reads, queued after b216.

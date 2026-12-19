# 207. A commits without hedging: a sampled belief, area revision, draft particles

* **Status quo** - A carries a soft map of probabilities between its 512 steps. A 50/50 link reads as "half joined", an
  average over options that matches no real window. Committed links get a zero in the map, and revision flips one
  link at a time when that step's probability falls below 0.3. Revision gained DINO FD 6.67 to 6.10 for free, but the
  errors the critics read are whole region layouts (part 23's busy_split), which single flips do not fix. A
  deterministic sharpening of the fed map (`map = sharp:0.5`) tied (part 21), so a sharper average alone is not it.
* **Improvement** - A's state holds one hypothesis it can still revise, not a blend of all of them. Yardstick: deploy
  A (hold1 best, or det1 if it wins) on four seeds with coolb1 B and revise 0.3: mean DINO FD at least 0.2 better,
  CLIP FD, struct AUC and stat_gap no worse, and the speck read (`probes/palette/speck_track.py`) no worse.
* **Code ready** - partial. `draw.py`'s `_Feed` transforms the fed map (stale, ema, sharp, reset) and `draw_a` revises;
  each arm below is a few lines on those. `a_loss` builds the first-guess map that a trained arm would change.
* **Time** - about 1 h of code per arm; a draw-time arm is four eval draws (about 30 card-min), a trained one a 75-min
  fork like hold1 plus its reads.

The owner raised the problem on 2026-11-23: committing constrains later decisions, which an image needs, but a bad
commit then misleads them, while soft states hedge every option. Ranked arms, cheapest gate first:

1. **The fed map is a sample, not an average.** Each link draws one logistic noise value at the start of the draw and
   keeps it. Its map value is `sigmoid((logit + noise) / tau)`, so it leans firmly to one side yet moves smoothly as
   the evidence moves, without re-rolling. Gate at draw time on the deploy A at tau 1 and 0.5 (two seeds; it is not
   what A was trained to read). Then a fork trained on the same sampled first guess (learning 48: train on the map
   as the sampler feeds it). Expect fewer specks and cleaner region edges, or a tie that clears the averaging of blame.
   **hedge1 (part 24):** at draw time DINO 5.86 to 18 at either tau; only the fork can test it.
   **samp1 (part 24):** closed; the trained fork reads 8.52 / 8.71 against hold1's 5.74 / 5.99, confetti on the sheet.
2. **A background belief for committed links** (owner, 2026-11-23). Keep each committed link's probability in a
   second map, as an EMA over steps, rather than the zero it gets now. Draw-time first: revise on the remembered
   belief, not one step's probability, so a flip follows lasting doubt and not one noisy step. Then a fork that feeds
   the belief to A as an input channel (a zero-start stem channel, as `fork` already handles), so a link's neighbours
   read its doubt and a revised link restarts from what A remembered. Links are binary, so "sample another" is the
   flip; the gain is in when to flip and what the neighbours know.
   **hedge1 (part 24):** draw-time belief 0.5 ties, 0.8 trades (fewer joins revised, link share 0.761, stat gap 0.17
   to 0.32). The fork's input channel is untested.
3. **Revise an area, not a link.** Where A's doubts cluster (several committed links below the cut within a few
   pixels), hide that patch and redraw it jointly over a few steps. Redrawing randomly chosen links from scratch
   scattered lone pixels before (learning 49), so this chooses the area A itself doubts and redraws it in context.
   **area1 (part 24):** closed; at 0.5 or 0.75 of the steps DINO +0.10 to +0.33 on two seeds, no arm leads.
4. **Draft particles.** Draw 4-8 drafts at once; every k steps drop the worst and copy the best, scored by A's own
   confidence on its commits or a critic. Best-of-16 on finished draws gained a little (learning 17); choosing midway,
   before the errors compound, is the untested part. **The 4-8x draw time is the owner's call.**
5. **Coarse decisions first.** Commit a few coarse choices early (how busy each area is) and draw details to match. The
   plan does this for layout; det1 tests it for busyness per window; a per-area detail map follows if det1 wins.
6. **A detector of wrong commits** trained on A's own draws: rev3 (self_flip) tests a form of it.

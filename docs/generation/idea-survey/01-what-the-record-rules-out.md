# What the record rules out, and what each idea must respect

[index](../idea-survey.md) · next: [the AR A](02-the-ar-a.md)

## Where the gap is

The chain (hold1 + bmshare1) reads about 5.7-5.9 DINO FD on the real plan and palette, and about 6.4 on the scene
prior's. The real-vs-real floor at n = 256 is 3.6-4.0, and B alone on real links reads 1.9-2.0, so A's links cost
about 3.8 DINO. A is the gap. What is known about that gap:

* **One-step tests do not see it** ([learning 60](../learnings.md)). hold1 is calibrated at 50, 90 and 99% hidden,
  and its 13x13 region-shape statistics match the reals within the floor.
* **It sits at region scale.** hold1 draws 143 regions a window against 149 real, and 12-18% of windows are over-
  or under-split. Corners and turns come about 18% too rarely, with too many straight vertical edges and lone
  diagonal joins. The tell is pixel-level shape read in context ([learning 46](../learnings.md)).
* **It is made early.** In the ladder, 70% of the FD gap falls in the first 30% of the draw ([learning
  39](../learnings.md)).
* **A regresses to the mean detail level** ([learning 33](../learnings.md)).

## What is spent

Spent on A's sampler: more steps, draw order, confidence order, temperature, sampled maps, belief, area revision and
particles that only re-sample (learnings 40, 55 and 56). What paid there: sq, the carried soft map, revision at 0.3
and the cooldown.

Spent on A's loss: width, the flip and self-flip losses, the detail token, LSD, MALIS 1-8, the corner loss and the
palette as an input (part 29, learnings 60-62). Training A to undo random or self-drawn flips is closed too
(learning 49).

Against a critic: DDO on A (free cells, learning 59), RAFT and refit (learning 17), the link-only critic (learning
58). Weight soups helped CLIP but not DINO.

Older lines: the Iris LoRA under DDO and DUO hit the wall ([the-wall](../the-wall.md)). Raster pixel heads drew flat
from exposure bias (learnings 25-30).

## Rules every idea here is checked against

| learning | the constraint it puts on an idea |
|---|---|
| 11, 21 | a layout needs sequential commits, and parallel draws of a relation break its logic |
| 13, 48, 60 | train on what the sampler sees; a teacher-forced loss cannot see A's draw error |
| 16, 17, 18 | use a critic's verdict, not its gradient; keep the judges out of the reward's feature space |
| 22, 26 | corrupt what an AR reads, at about the data's own noise rate; scheduled sampling with real targets fails |
| 30 | a causal critic's tilt p·exp(D) cured a raster head's flatness at draw time |
| 34, 37 | a draw-time repair treats a symptom; the owner does not accept a correction of A's flaws as the fix |
| 41, 54 | draw jointly what a later stage reads together; put what cooling shrinks before what you cool |
| 57, 59 | train against a critic only with a brake, a critic that keeps learning, and no free cell |
| 61 | a loss weight that depends on the label moves the sampler's rates; read its push first |
| 35, 53, 62 | decide on paired seeds (8 seeds, 100-800), on every discriminator, on seeds the arm was not picked on |

**Owner rules that shape the list.** Best-of-k and particles at draw time are the owner's call, so draw-time
search shows up below as a deploy option or as a diagnostic, never as the fix. A big architecture change gets a
heads-up first. New code goes behind a knob that is off in every recipe.

## Three structural facts that recur below

1. **Real links are an equality relation.** A link is "same palette index", so the links of any real window are
   transitive. An output space that can say "joined to L, cut from U, while L and U are joined" covers states that
   no real window has. hold1 shows this as cuts inside joined regions (learning 21), and arl1 can draw it too
   ([part 2](02-the-ar-a.md)).
2. **An AR has an exact likelihood, and a masked model does not.** That makes an AR the natural target for
   on-policy RL, for DDO and for scoring other models' draws. It also makes it a usable energy.
3. **Every route that worked moved whole regions or smooth outputs.** That covers B under DDO and DUO on Iris. A's
   moves are single links, which is why the critic routes found free cells. A representation whose moves are
   regions or strokes changes which methods apply ([part 5](05-new-representations.md)).

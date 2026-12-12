---
name: weakness-review
description: Read the current best generator end to end - architecture, data, how it learns, sampler, evaluation and
what each metric costs - and find what could stop it learning to draw dataset-indistinguishable pixel art; isolate which
stage loses what, measure the cheap suspicions, fix what is sensible, write it up, and put the real decisions to the
owner. Use whenever the owner asks for weak points, structural problems, "what could stop it learning", "why is it
stalling", "are we hitting the wall again", "where do we stand", how to use the data better, which evals to run how
often, a step back or a big-picture reassessment of a generator, even if they don't say "review". Also use it when asked
what the generator work has learned, to extract or update the generator learnings (the rules in
docs/generation/learnings.md, the evidence in docs/generation/learnings/by-day.md). Also run it unprompted at a
milestone - a run finishes or stalls, a test changes the picture, or the queue runs out of promising work.
---

# Structural weakness review of the current generator

The owner asks this every few runs, usually while a trainer has the card and
there is time to think. The answer they want lists the reasons the current
design **cannot** reach the goal however long it trains, each with a
principled fix, so the next long run is not spent hitting the same wall. The
goal is images no statistic, DINO, SigLIP or pixel discriminator can tell
from the dataset, on big scenes, from a cheap model. A list of knobs to
sweep is not what they asked for. They have said so: "always prefer the
principled, structural and correct fixes instead of band-aids on a broken
base idea."

## 0. Read what is already learned

Read `docs/generation/learnings.md` (the rules) and the last three days of
`docs/generation/learnings/by-day.md`.
Check every suspicion against it before you list it, and after the review add
what the review measured. [learnings.md](learnings.md) is the procedure and
the bar a learning has to pass.

## 1. Find the current best and read all of it

The current best is the design the newest result says to continue. It is
not always the newest file. Find it in this order:
- the running card job: `systemctl --user list-units 'pad-job-*'`, then its
  `scratchpad/queue*.sh`;
- the newest section of the generator's write-up (`docs/generation.md`, then the
  topic it points to, e.g. `docs/generation/palette-index/coarse-to-fine.md`);
- the TODO entries for it.

Then read the whole pipeline the images go through, as code, not as the
write-up's summary:
- the data builder, and what it filters;
- the representation, with its encode and decode;
- the network's forward pass;
- the loss, and what its target means;
- the sampler, every step of it;
- any finisher or hop after the sampler;
- the bench and the suite (`probes/gen_metrics.py`, `gen.evaluate`), and
  which crop of which real it compares to.

Read the latest eval lines in its log as well. Two earlier reviews found their
best points by tracing one tensor through the code. "A slot is the n-th hue by
area, not a colour" was one. "The window has no idea where it sits in its
scene" was the other.

Before listing anything, collect the owner's standing decisions, so that
nothing they have already settled is proposed again. They are in the write-up,
the TODO entry, memory, and this conversation. Examples: the constant LR is on
purpose; 2x2 pixel folding was rejected; the palette is handled after
structure.

## 2. Look through each lens

For each lens, ask "does this make the target unlearnable, or unmeasurable?"
Ask it rather than "could this be better". A finding needs a mechanism.

- **Representation.** Does a token or channel mean the same thing in every
  image? Per-scene slot orders and lightness bands are one way it fails.
  Ask what the decode throws away, and what the snap hides from the loss or
  the critics. Snapping mid-sample let the generator fool the critics with
  invisible changes.
- **Output locality.** Can neighbouring patches agree with each other?
  Examples: a linear unpatchify writing each patch alone, or a head that
  never sees its neighbours' choices.
- **Loss against goal.** Does the optimum of the loss give the dataset's
  distribution? A regression target blurs: MSE KD blurred the few-step
  students. Check whether the loss fits a mean where the data is multimodal,
  and whether it is read only inside a mask the sampler ignores.
- **Sampler against training.** Does the sampler see only inputs that
  training showed it? Look at the noise grid and shift, self-conditioning,
  the cfg drop rate, and a last hard step. Count both sides. The first run
  of this review found that SD3's shift 3 trained 0.05% of steps above
  t 0.9, where the sampler places every pixel. There the model was wrong
  for 44% of cells, where reading its own input would have been wrong for
  10%.
- **Conditioning coverage.** Can the condition say everything that differs
  between two reals? Caption, palette, the window's place, the scene's
  size, taste. Is the caption actually read? Compare held-out loss with a
  shuffled caption.
- **Data.** Count the rows and how much of each scene a crop covers. Check
  what the gates and the taste cut throw away, and whether the training
  crop matches what the bench reads. The CLAUDE.md pixel-art rules apply:
  NEAREST, integer scales, alpha masked, augment within the medium.
- **Optimisation.** Check how much of the EMA's init is left at the end of
  the run, the effective batch, gradient noise against the signal, and a
  capacity or step budget the run cannot reach in hours of card.
- **Evaluation.** Is the progress bar's noise smaller than the change being
  looked for? Raw-weight FD32 wanders ±7, for example. Does the bench crop
  what the model drew? Is a judge's label circular? Does anything measure
  the whole scene?
- **Cost.** At this model's rate, is the end state cheap enough to be worth
  reaching? See `generation-time-budget` in memory, and "throughput is a
  requirement".

## 2b. Isolate the stages

A chain (L4 -> L2 -> G9 hop, or whatever is current) hides which stage loses
what. Feed each stage the bench's *real* input in turn and score its output on
the same suite. The first stage whose output falls away from the real-vs-real
floor is where the gap is. `scratchpad/l4_where.py` is the pattern: on
2026-11-14 it showed G9 keeps the variety (0.975 cluster coverage), L2 loses
most of it even from real layouts (0.65), and L4 halves it again. An earlier
review would have blamed L4, which got 33,500 steps against L2's 7,000.

Also count each stage's training: steps, train hours, and whether its loss
was still falling when it stopped. A stage that lost the card early is a
cheaper fix than a redesign.

## 2c. Data use

Ask what the data could still give and is not giving:
- **Coverage.** Rows used against rows available (v1 146k against data v2's
  2.55M), how often a row is seen per run, and which part of each scene a
  crop ever reads.
- **Balance.** The training mix over SigLIP clusters, against the draws'
  mix. Two thirds of draws in 7% of the data is a learning failure, not a
  data one, but check before concluding which.
- **Conditioning.** Which rows train without their condition (data v2's
  uncaptioned rows get "pixel art"), and whether each stage reads the
  condition at all (shuffled-caption loss beside the held-out loss).
- **Stage-specific data.** A detail stage learns from every window of every
  scene, but a layout stage needs whole scenes. Check whether each stage gets
  the data it needs.

## 2d. Evaluation tiers and their cost

List every metric the run reports, or could report, with its cost per eval
(card seconds or CPU seconds) and its noise. Measure the noise as the spread
of the same checkpoint over two seeds, or of two disjoint real sets. Then
place each metric in a tier:

| tier | when | what belongs there |
|---|---|---|
| cheap | every 10-min save | held-out loss, shuffled-caption loss, token stats on a few draws |
| suite | about hourly | sig_clusters / sig_hit, clip and DINO FD32, stat_gap, struct and pixel critics, on a draw set |
| rare | milestones only | full-scene draws, retrained critics, the isolation test, real-vs-real floors |

**The budget is 10% of a run's card time for evaluation** (owner,
2026-11-14). Fit the suite inside it by drawing fewer images, evaluating less
often, or both. Choose by the metric's noise against the change being looked
for: a 128-draw set whose noise is larger than one eval's improvement is
wasted card time. On 2026-11-14 L2 spent about 7 of every 37 minutes on two
draw sets, about 20%.

**A metric passes when the draws sit within the real-vs-real floor**: two
disjoint real sets on the same bench (owner, 2026-11-14). Measure each
bench's floor once and store it beside the bench, then report every metric
as its distance from that floor rather than as a bare number. A metric
without a measured floor says so.

## 2e. Every other angle: brainstorm wide, then look further

The lenses above are where earlier reviews found things, not the edge of the
search. The owner wants everything looked at. Before ranking, brainstorm at
least thirty concrete suspicions across the angles. Write each one
down, even a weak one, and then go looking for the ones the list misses. A
review that only checked the named angles has not finished. The best finds
so far were in places nobody had listed: "a slot is the n-th hue by area",
"the window does not know where it sits in its scene", "94% of rows train
captionless because only v1's parts were built".

The angles, from the goal's measure through to the process, are in [angles.md](angles.md). Read it
and go through every heading.

## 3. Check what is cheap to check

When a few hundred rows, one forward pass or a minute of CPU can turn a
suspicion into a number, measure it before reporting. Use `taskset -c 8-19
CUDA_VISIBLE_DEVICES=` and check free RAM first, because a trainer is usually
up. Past checks that settled a point this way:
- hue resultant length 0.357 per slot;
- 42% of scenes over 256, with 31% of their pixels never in a window;
- 146k scenes at taste ≥ 3.0 against 51k at 4.0.

A suspicion that needs the card is proposed with its expected cost, not
run. Never put a second card job beside a trainer. Quote a null with its
bound (CLAUDE.md).

## 4. Report

Rank by expected value: how much of the remaining gap the point could explain,
over the hours its fix costs. Give each point:

1. **What**: one sentence.
2. **Evidence**: the line of code, the number you measured, or the
   result that shows it.
3. **Why it blocks learning**: the mechanism.
4. **Fix**: the structural one, with any cheaper fallback, and a citation
   where a paper did it.
5. **Cost**: lines of code, card hours, and whether it needs a retrain or
   can warm-start.

Also say what you looked at and cleared, in a line or two. Then say which
points you think matter most, and why.

Open the report with where the run stands: each metric's distance from its
real-vs-real floor, the stage isolation, and each stage's training state. Add
the eval-tier table with its costs and the share of card time it takes.

Write the list into the generator's write-up, next to the run it reviews,
under a heading such as "What could still stop <run> learning the data
(review, <date>)". Then give a short ranked summary in chat.

Then add the review's results-backed learnings to
`docs/generation/learnings.md`, following [learnings.md](learnings.md). Do the
same after any result that changes the picture, not only after a review.

**What the review may do on its own (owner, 2026-11-14).** It has a free hand
to do anything that plausibly moves the goal and is sensible and responsible.
That includes:
- running CPU checks;
- changing eval schedules and draw counts;
- reordering or replacing queued runs;
- data changes for the next run: filters, sampling weights, crops;
- building and launching a fix that is reversible.

It stays inside CLAUDE.md and the standing rules:
- never delete images, rows or checkpoints the owner has not cleared;
- never put two card jobs side by side;
- stop trainers only with `stop_run.sh`;
- no commits;
- leave settled decisions closed.

Put to the owner, with **AskUserQuestion**, only what is theirs to decide:
- a direction change that costs days of card;
- something irreversible;
- a trade between goals they have not ranked.

Record what was done without asking in the write-up, so they can undo it.

For the answers to those questions:
- *Build*: implement it behind a flag, or as the next run's script, with
  a CPU check. Give the run's expectation and next step in the write-up.
- *Later*: a TODO entry with the four header lines (see TODO.md's rule).
- *Skip*: record it in the write-up with the owner's reason, so the next
  review does not raise it again.

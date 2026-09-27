## 99. `/label`'s default queue serves the most label-starved question, 100 cards at a time

* **Status quo** - the default deck is a fixed tuple,
  `browse_label.DECK = ("prefhi", "gate", "suspects", "medium", "random")`,
  served in `RUN = 30` card runs, and `prefhi` leads it. Nothing in it reads
  how many labels a question has or needs. Meanwhile every head is limited by
  its labels, not its vector (§ 14ey: seven representation changes inside
  ±.002): kind is 0.56 balanced accuracy on 3,977 answers, outline has 177,
  viewpoint 227, dither 810, edges 525, with CIs of ±.02-.07 that no model
  change can show through. The one deck that moved a head moved it by labels
  (kind 0.632 -> 0.708, § 4g). The attrs deck's `?focus=&until=` already has
  the idea of a per-value target (`focus_need`), for one attribute, by url.
* **Improvement** - one config list of **(deck, target, why)** in priority
  order, e.g. `("medium:random", 600, "pixel-art prior on today's corpus")`.
  The default queue serves the first deck whose target is unmet, **100 cards
  in a row** (one question read once), then re-reads the list. A met target
  drops out on its own, the way `focus_need` lapses. `prefhi` becomes one
  entry in the list with its own target (owner, 2026-09-27), not the leader.
  `random` stays last and never empty. The targets are **proposed by learning
  curves**, approved by the owner: refit each head at 25/50/100% of its labels
  in entry 51's harness (CPU, ~1h for all of them); a task still climbing at
  100% gets a target sized off the slope, a flat one gets none. The blind
  re-asks of entry 100 ride inside every deck. **Yardstick** - the per-task
  learning curve re-read after each target is met: the gain per 100 cards is
  what decides the next target, and a deck whose curve went flat leaves the
  list.
* **Code ready** - partial. The sub-deck machinery (`deck_items`, `DECK`,
  `RUN`, the client announcing a deck change) and every deck's own draw exist.
  Missing: the config list, the target counter per deck (a count over the
  answer log of entry 100, or the existing tables until it lands), the
  learning-curve probe, and a dashboard line per deck (have / target).
  Needed decks that do not exist yet: the SEEN four as uniform random draws
  (the attrs deck is stratified, which is right for P(answer | score) and wrong
  for a prior), content chips (entry 101), style triplets (entry 103).
* **Time** - the learning curves ~1h CPU; the scheduler ~half a day, one
  `browse_label` change plus `./restart-browse.sh`.

The first list, for the owner to approve once the curves are in:

| deck | why it is on the list |
|---|---|
| `medium:again` | the old medium answers re-asked, ranked (entry 100) - the owner's standard moved |
| `medium:random` | the pixel-art prior on the post-gate corpus; entry 76's 200 `:random` cards are the first of them |
| `kind` | the starved kinds (entry 13) |
| `outline`, `viewpoint`, `dither`, `edges`, uniform | 177-810 answers each, all blind at ±.02-.07 |
| `content` chips | entry 101's eval set, and entry 102's question |
| `style` triplets | entry 103's eval set |
| `prefhi` | the taste model's top (§ 14el) |

**Done 2026-09-27.** The learning curves are § 14ez (`probes/label_curves.py`,
63 min CPU). The SEEN four still climb, at +.0048 to +.0185 per 100 cards;
reject, pixel art, kind and pref are flat, at +.0000 to +.0005.
`browse_label.QUEUE` is the list:

1. `gate`, until its cohort is dealt out.
2. `attrs:viewpoint`, to 2,439.
3. `attrs:outline`, to 1,501.
4. `attrs:edges`, to 1,956.
5. `attrs:dither`, to 1,934.
6. `medium`, `suspects` and `prefhi`, at 0. They are kept in the list so the
   dashboard says why they are off.
7. `random`, last.

A run is `RUN = 100` cards. The dashboard shows have / target for each deck.

The SEEN decks are the attrs draw focused on one attribute. That draw is
stratified, not uniform: it is right for training the heads, which is what
the curves price, and wrong for a corpus prior, which nothing here needs yet.

`medium:again`, content chips and style triplets each add a row to `QUEUE`
when entries 100, 101 and 103 build their decks.

**Re-read the curves after each target is met.** The next target comes from
that re-read.

The owner approved this list on 2026-09-27. A focused attrs draw takes 150 s
(edges) to 270 s (viewpoint) cold, so `browse.serve` fills all four in a
background thread at startup. Without that, the first card of each run would
stall the page.

# 96. Auto-reject arrivals with the combined gate

* **Status quo** - 44.0% of arrivals are bad (393 uniform cards,
  docs/measured/bookkeeping.md § 14es) and nothing retires them until a person
  or a one-off fire does. The combined gate is fit and frozen
  (`.gate_combined.pkl`, arrivals AUC 0.901; at a 0.5% pref>=4 loss it catches
  48% of arrival bads for 2% of keeps), and **720 band cards are dealt and
  waiting** at `/label?q=suspects` as `certify:arrivals:band`, 120 per band
  over the top 0-5 / 5-10 / ... / 25-30% of 200,000 scored arrivals,
  interleaved. The stratum is in each fact's value
  (`certify:arrivals:band:<lo>-<hi>`, with the frozen `p`).
* **Improvement** - a pipeline stage that scores every newly embedded row and
  retires + purges the ones over the cut. Yardstick, owner's: as much bad as
  possible without hurting the good, i.e. the cut is the deepest band edge
  whose cumulative precision and pref>=4 loss both clear, § 14en's method -
  per band and cumulative precision with entry 43's one-sided 95% bound, and
  the arrival keep-loss at that cut on the uniform deck. The owner sets the
  bar from the band table, as for § 14en.
* **Code ready** - partial. `probes/gate_combined.py` fits, reports and
  freezes; `score(db, ids)` returns P(bad) for any ids. `probes/gate_deck.py
  --bands` dealt the deck. Missing: the band read-out, the stage.
* **Time** - the 720 cards (person), then ~1h for the read-out and ~3h for the
  stage; no card beyond the stage's own rate (score() is CPU on stored
  vectors - measure it on 20k before wiring it in).

## Resume here, in order

1. **Read the bands.** Join the `certify:arrivals:band` facts to their
   `reject_suspect` verdicts (`:notpix` counts as bad); per stratum n, bad
   share, lower bound; cumulative from the top. A second look of ~720 cards
   over the same bands (a new seed in `gate_deck.bands`, so a different
   sample) before arming, as § 14en had two - the first look picks the cut,
   the second confirms it on labels it did not choose.
2. **Refit on the new answers** (`gate_combined.py` re-freezes), and check the
   bands' precision did not come from the model that dealt them: the 720 are
   in-sample after the refit, so the cut is read from the *first* freeze's `p`
   stored in each fact, never from a re-score.
3. **The stage**, after `embed-image`: pending by SQL (embedded, no gate
   verdict yet), `dupes.last()` first in its ORDER BY, per-chunk commits, a
   verdict row per scored image so it leaves the pending set. Retire over the
   cut via `ingest.retire` with families as head77 did, purge on reject, and
   **never touch an image a person has answered**. `pad/cli.py` entry for a
   dry run that prints what the cut would take.
4. Re-deal a small uniform arrivals deck every few weeks: the source mix moves
   and this gate was fit on the 14 days before 2026-09-23.

Ruled out on the way: embedding before `clean` (§ 14er); the aspect-ratio
rule (dropped by the owner).

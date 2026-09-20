## 76. Arm the medium gate to retire, on one deck of 110 cards

* **Status quo** - `medium.GATE = 0.05` is a **skip, not a retirement**: an
  image under it is held back from the captioners and stays live forever. The
  one retirement it ever made is entry 59's - 16,439 rows on **104/104** gate
  cards, lb 0.965 - and deliberately only over the population those cards were
  drawn from (§ 14dp). Since then the corpus went 689,529 -> 8,012,543 live and
  the source mix moved under it, so that bound now describes a twelfth of this
  corpus. **36,471 live scored rows sit under the gate unanswered** (17,262
  under 0.02); 3,925,794 rows are not scored at all yet, so the set grows as
  `medium` catches up.
* **The head is accurate enough, and that is measured, not assumed**
  (`pad medium --fit`, 2026-09-20, 7,623 answers / 2,021 not pixel art):
  P(pixel art) **AUC 0.9846** under family folds, and held out by whole source
  it beats the zero-shot score everywhere - hf:opengameart 0.9782 (0.9770),
  reddit:PixelArt 0.9611 (0.9211), itch 0.9191 (0.8000), reddit:IndieDev 0.9026
  (0.8240), reddit:gamedevscreens 0.8935 (0.8417). So what stands between the
  gate and a retirement is **not the model's accuracy**; it is that no bound
  has been read on *this* population.
* **Improvement** - make the gate standing instead of one-off:
  `pad medium --gate-deck 110`, answer it, `pad medium --retire-gate --apply`,
  and repeat per round rather than once per corpus. Yardstick: unchanged and
  already coded - `retire_gate` refuses to fire below `suspects.BAR` (exact
  two-sided 95% lower bound 0.95, so 72/72 clean or ~93 with one miss) and
  retires only rows dealt-before, so a cohort that misses costs 110 cards and
  nothing else. **Two looks before it is standing**, as entry 43 requires of any
  rule that rejects without asking: the first clean cohort fires once, a second
  fresh cohort arms it per round. If 0.05 misses, the fallback is 0.02 (17,262
  rows) and another deck - not a retune of the head.
* **The labels this needs, and it is the whole ask: 110 + 40 cards.** 110
  `:gate` cards is the certification. The 40 `:random` cards the next
  `pad medium --round` deals anyway are worth answering beside them, because
  the labelled set is where the corpus no longer is: **spriters has 210 labels
  against 4.42M live rows and pixilart has none against 2.10M** - together 81%
  of the corpus and neither one big enough in the labels to be held out as a
  source at all. The gate deck is uniform over what the gate holds back, which
  is 17,012 spriters rows today, so one deck repairs the larger half of that
  gap for free. The **kind** head is the weak one (balanced accuracy 0.713;
  screenshot 52/112, vector 37/61, digital painting 86/152) and needs **no
  cards for this**: nothing in the retirement reads the kind, only P(pixel
  art). Those cards belong to entry 13.
* **Code ready** - **yes, all of it**: `deal_gate`, `retire_gate`,
  `_gated(before=)`, the `:gate` stratum and `/label?q=medium`.
* **Time** - one labelling session (~150 cards), minutes of CPU. No card.

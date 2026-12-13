# Contradictory captions in PLAN (2026-10-30)

previous: [DUO's first two hours, and Iris's base in int8
(2026-10-30)](14-duo-s-first-two-hours-and-iris-s-base-in-int8-2026.md) · part of [Past DDO: what the critics read, what
the literature adds, and the next steps per outcome](../past-ddo.md) · next: [The colour term off, an orphan term on
(2026-10-30)](16-the-colour-term-off-an-orphan-term-on-2026-10-30.md)

The retrieved bench's prompts pair a qwen3-vl title with a *neighbour's* florence2 description, and its subject is
another one than the title's on **0.696 [0.607, 0.775]** of 125 prompts (`probes/caption_conflict.py`: the title's
first vocabulary noun has to be the description's first-sentence subject or a WordNet kind of it). Training's PLAN
pairs the title with the image's *own* florence2, and that disagrees on **0.512 [0.493, 0.531]** of 2,614 rows. On
those rows the noun head's tags carry the title's subject 0.555 of the time (0.881 where the two agree), so florence2
is the one that is wrong more often, as § 14hu's 0.51 against 0.73 says.

From DUO hour 5 the plan paragraph is florence2 only where it agrees with the title, and otherwise the image's
nouns:v1 tags, likeliest first ("It shows horn, warrior, armor, ..."; precision 0.877, § 14jd). The new bench
`scratchpad/scene128_retr_agree` (`AGREE=20 plan_prompts.py retrieve`) uses the first of the top 20 neighbours whose
florence2 agrees. It falls back to tags on 30 of 128 prompts. The hourly benches stay on `scene128_retr` so the
hours compare. A fresh long qwen3-vl description (~4 h of card) is held as the lever if conflicts persist. Its own
invention rate has to be measured first, because a longer answer than § 14hx's 0.135 one-sentence caption may
invent more.

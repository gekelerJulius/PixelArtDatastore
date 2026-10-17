## 14je. Which of the owner's open decks a model can answer: the hand deck maybe, taste as a pre-screen, the reject card not at all

*2026-10-17, `probes/blind_owner.py` (draw, then `--score`), labels in
`probes/blind_owner_labels.txt`, committed in the conversation before the key
was opened. Entries 109, 103, 48, 50, 86. Same protocol as § 14fp.*

Cards the owner had answered were drawn by `md5(key || "blind-2026-10-17")`,
the answers sealed to a file, and Opus 5.5 labelled contact sheets of the
images alone (grey 128, integer NEAREST). The draws were these:

* 30 `hand` cards (109): a, b and two more by each side's author.
* 10 style triplets (103): every card whose three files are still on disk.
* 40 `v:reject_suspect` cards (48, 50): 20 keeps and 20 rejects, each image's
  latest answer, outside any deck.
* 35 `f:pref` cards (86): six of each score and five `notpix`.

| deck | agreement | reading |
|---|---|---|
| hand (109) | **20/22 [0.708, 0.989]** where both decided; 7/7 of my "same" were the owner's | promising, too few for a merge bar of ub <= 5%: next is the other ~113 answered cards, then the 357 open ones |
| style (103) | 7/10 [0.348, 0.933] | no reading at n = 10 |
| reject (48, 50) | **24/40 [0.433, 0.751]**, chance is 0.5 | not usable. I rejected 7 keeps and kept 9 rejects |
| pref (86) | exact 22/35 [0.449, 0.785]; within one point **26/26** where both scored | a pre-screen only, about 0.27 low on average and one point low at 4-5. `notpix` agreed 29/35, with misses both ways |

The two `hand` misses were both me calling "different" where the owner said
"same". The owner was unsure on 5 cards, and I called 4 of them "different".

The reject sample has the same trouble as § 14fp's sample 3: the answers are
September answers under the looser standard (the owner kept Paper Mario), so
part of the 0.60 is the label and not the labeller. That does not rescue it.
The deck exists to learn the owner's line, and on these cards a model does
not draw it.

Taste is the owner's by definition, and 86 waits on build step 1 anyway.

Not tested, and why:

* Decks already read: medium (76, 100, 104) and attributes (30) in § 14fp and
  § 14aw, noun chips (140) in § 14fr. Kappa 0.777 there is ~11% disagreement,
  the size of the invention rates being measured. 100 is the owner's
  self-agreement, which only the owner can supply.
* 119 has no owner answers to score against.
* 39: 102 of its 108 labelled images are purged.
* 127: tap cards do not suit a contact sheet.
* 56, 117, 92 and 93 need code or build step 1 first.
* 98, 118 and 126 owe no labels.

"""Entry 106: how far a second labeller's blind fg answers agree with the
owner's, under the rules written on the card (§ 14fg).

    .venv/bin/python probes/fg_agreement.py [probes/fg_blind_labels.txt]

The labels file is `<image_id> right|wrong|nosubject` per line, made from the
card images without seeing the owner's answer. Right against not-right is the
kappa that matters: only a card both call right enters a mask's scoring set.
"""
import sys
from collections import Counter

sys.path.insert(0, ".")
from sklearn.metrics import cohen_kappa_score as kappa

from pad import db as d, bg, util

db = d.connect()
mine = {int(i): v for i, v in (l.split() for l in open(sys.argv[1] if len(sys.argv) > 1
                                                       else "probes/fg_blind_labels.txt"))}
own = dict(db.execute("""SELECT DISTINCT ON (image_id) image_id, value FROM answers
  WHERE task = 'f:fg' ORDER BY image_id, at DESC""").fetchall())
src = dict(db.execute("SELECT image_id, source FROM image_facts WHERE attr = ? AND image_id = ANY(?)",
                      (bg.FG, list(mine))).fetchall())
ids = sorted(mine)
a, b = [own[i] for i in ids], [mine[i] for i in ids]
agree = sum(x == y for x, y in zip(a, b))
print(f"{len(ids)} cards: 3-class kappa {kappa(a, b):.3f}, right-vs-not"
      f" {kappa([x == 'right' for x in a], [x == 'right' for x in b]):.3f},"
      f" agree {agree} {util.ci(agree, len(ids))}")
print("owner x second:", dict(Counter(zip(a, b))))
for s in ("probe:student", "probe:toonout"):
    k = [n for n, i in enumerate(ids) if src.get(i) == s]
    print(f"  {s}: {len(k)} cards, kappa {kappa([a[n] for n in k], [b[n] for n in k]):.3f}")
print(f"both right {sum(x == y == 'right' for x, y in zip(a, b))},"
      f" both wrong {sum(x == y == 'wrong' for x, y in zip(a, b))}, unclear {len(ids) - agree}")
for i, x, y in zip(ids, a, b):
    if x != y:
        print(f"  {i} {src.get(i)}: owner {x}, second {y}")

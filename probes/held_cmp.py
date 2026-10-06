"""Is recipe B better than recipe A on the held cards, paired? Two totals on
241 cards each carry a +-14-card 95% interval, so 161 against 163 says
nothing; the cards only one of the two gets right do. An argument is a run's
held_cards.json (the training decode) or held_decodes.json:<decode>.

  probes/held_cmp.py scratchpad/obj_a/held_cards.json scratchpad/obj_b/held_decodes.json:960
"""
import json
import math
import sys
from pathlib import Path

from scipy.stats import binomtest


def per(arg):
    path, _, decode = arg.partition(".json:")
    d = json.loads(Path(path if path.endswith(".json") else path + ".json").read_text())
    p = d["per"][decode] if decode else d["per"]
    return {int(i): v[0] if isinstance(v, list) else v for i, v in p.items()}, set(d["fair"])


(a, fair), (b, _) = per(sys.argv[1]), per(sys.argv[2])
for name, ids in (("held", sorted(a.keys() & b.keys())), ("fair", sorted(a.keys() & b.keys() & fair))):
    win = sum(b[i] and not a[i] for i in ids)
    loss = sum(a[i] and not b[i] for i in ids)
    d, n = win - loss, len(ids)
    # the paired difference's 95% interval, in cards: what "no difference" is bounded by
    half = 1.96 * math.sqrt(max(0, win + loss - d * d / n)) if n else 0
    p = binomtest(win, win + loss).pvalue if win + loss else 1.0
    print(f"{name}: A {sum(a[i] for i in ids)}/{n}, B {sum(b[i] for i in ids)}/{n} | B wins {win}, loses {loss}:"
          f" {d:+d} cards, 95% [{d - half:+.1f}, {d + half:+.1f}], McNemar p={p:.3f}")

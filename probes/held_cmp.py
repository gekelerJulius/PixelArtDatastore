"""Is recipe B better than recipe A on the held cards, paired? Two totals on
241 cards each carry a +-14-card 95% interval, so 161 against 163 says
nothing; the cards only one of the two gets right do. An argument is a run's
held_cards.json (the training decode) or held_decodes.json:<decode>.
--any scores against every cut the owner graded right for a card, not only
the stored one: 50 of the 73 cuts L's 960 decode missed were acceptable, so
the stored cut alone mostly measures agreement with one convention.

  probes/held_cmp.py scratchpad/obj_a/held_cards.json scratchpad/obj_b/held_decodes.json:960 [--any]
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
    k = int("--any" in sys.argv)
    if k and not all(isinstance(v, list) for v in p.values()):
        sys.exit(f"{arg} has no any-right-cut column (written before it existed)")
    return {int(i): v[k] if isinstance(v, list) else v for i, v in p.items()}, set(d["fair"])


args = [a for a in sys.argv[1:] if a != "--any"]
(a, fair), (b, _) = per(args[0]), per(args[1])
for name, ids in (("held", sorted(a.keys() & b.keys())), ("fair", sorted(a.keys() & b.keys() & fair))):
    win = sum(b[i] and not a[i] for i in ids)
    loss = sum(a[i] and not b[i] for i in ids)
    d, n = win - loss, len(ids)
    # the paired difference's 95% interval, in cards: what "no difference" is bounded by
    half = 1.96 * math.sqrt(max(0, win + loss - d * d / n)) if n else 0
    p = binomtest(win, win + loss).pvalue if win + loss else 1.0
    print(f"{name}: A {sum(a[i] for i in ids)}/{n}, B {sum(b[i] for i in ids)}/{n} | B wins {win}, loses {loss}:"
          f" {d:+d} cards, 95% [{d - half:+.1f}, {d + half:+.1f}], McNemar p={p:.3f}")

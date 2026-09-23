"""Score the two blind arms against the human key on the same 60 cards.

Lenient scoring throughout (`facets.agree`), because `facets.ALIKE` names the
pairs that are not a disagreement; strict is printed beside it. Per-class
recall is the number that matters on `dither`: a constant "no dithering"
scores the base rate and § 14ac's whole finding was that qwen *is* that
constant, which pooled accuracy cannot show.
"""
import json
from scipy.stats import binomtest
from pad import db as dbmod, facets

cards = {c["card"]: c["id"] for c in json.load(open("probes/blind_sample.json"))}
arms = {n: json.load(open(f"probes/blind_{n}.json"))
        for n in ("claude", "qwen")}
db = dbmod.connect()
key = {}
for r in db.execute(f"SELECT image_id, attr, value FROM attributes"
                    f" WHERE attr IN ({facets.ask_sql()})"):
    key.setdefault(r["image_id"], {})[r["attr"]] = r["value"]


def ci(k, n):
    c = binomtest(k, n).proportion_ci()
    return f"{k/n:.3f} [{c.low:.3f}, {c.high:.3f}]"


print(f"{'attr':10s} {'arm':7s} {'n':>4s} {'maj':>6s} {'strict':>7s}"
      f"  {'lenient':>21s} {'unclear':>8s}")
for attr in facets.ASKED:
    pairs = {n: [(key[i][attr], arms[n][c][attr]) for c, i in cards.items()
                 if attr in key.get(i, ())] for n in arms}
    n_h = len(pairs["claude"])
    if not n_h:
        continue
    maj = max(sum(h == v for h, _ in pairs["claude"])
              for v in {h for h, _ in pairs["claude"]}) / n_h
    hum_unc = sum(h == facets.UNCLEAR for h, _ in pairs["claude"])
    for arm in arms:
        p = pairs[arm]
        print(f"{attr:10s} {arm:7s} {len(p):4d} {maj:6.3f}"
              f" {sum(h == m for h, m in p)/len(p):7.3f}"
              f"  {ci(sum(facets.agree(h, m) for h, m in p), len(p)):>21s}"
              f" {sum(m == facets.UNCLEAR for _, m in p):8d}")
    print(f"{'':10s} {'human':7s} {n_h:4d} {'':6s} {'':7s} {'':21s} {hum_unc:8d}")

    # per human class, so a constant classifier cannot hide in the base rate
    for v in sorted({h for h, _ in pairs["claude"]}):
        row = "  " + f"{v!r} n={sum(h == v for h, _ in pairs['claude'])}"
        for arm in arms:
            hit = [facets.agree(h, m) for h, m in pairs[arm] if h == v]
            row += f"   {arm} {sum(hit)}/{len(hit)}"
        print(row)
    # the two arms against each other, and McNemar on the human key
    b = sum(facets.agree(h, m1) and not facets.agree(h, m2)
            for (h, m1), (_, m2) in zip(pairs["claude"], pairs["qwen"]))
    c_ = sum(facets.agree(h, m2) and not facets.agree(h, m1)
             for (h, m1), (_, m2) in zip(pairs["claude"], pairs["qwen"]))
    same = sum(facets.agree(m1, m2)
               for (_, m1), (_, m2) in zip(pairs["claude"], pairs["qwen"]))
    p = binomtest(b, b + c_).pvalue if b + c_ else 1.0
    print(f"  claude-qwen agree {same}/{n_h}; McNemar claude {b} / qwen {c_}"
          f"  p={p:.3f}")

# every card, both arms, on the four questions - what a disagreement looks like
print("\ndisagreements (card, attr: human -> claude / qwen)")
for c, i in sorted(cards.items()):
    for attr in facets.ASKED:
        h = key.get(i, {}).get(attr)
        if h is None:
            continue
        a, q = arms["claude"][c][attr], arms["qwen"][c][attr]
        if not (facets.agree(h, a) and facets.agree(h, q)):
            print(f"  {c} {attr:9s} {h!r:24s} -> {a!r:24s} / {q!r}")

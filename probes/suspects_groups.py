"""Entry 43: do the deck's answers cluster by where an image came from?

A group is the OpenGameArt submission (`meta.url`), the subreddit (`meta.sub`)
or, when neither exists, the source. Read three ways, because only one of them
is unbiased:

* the `random` bands - uniform over the population, so the exact interval on
  them is the group's reject rate as a corpus-wide question, at the n a few
  cards per round buys;
* the `top` bands - uniform over where that round's rule fires, so a group's
  rate there is about the rule, not the corpus;
* every answered card, which is the deck's own tail-heavy sampling and is
  quoted only to show how many answers a group has at all.

Cards drawn before the snapshot carried a path (the 138 pilot cards) have no
group and are counted apart rather than folded into a baseline.

    env -u PYTHONPATH .venv/bin/python -m probes.suspects_groups [min_cards]
"""
import collections
import json
import sys

from scipy.stats import binomtest

from pad import db as dbmod
from pad import suspects

MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 3

db = dbmod.connect()
meta = {p: m for p, m in db.execute("SELECT path, meta FROM images")}
meta.update((p, m) for p, m in db.execute("SELECT path, meta FROM rejects"))
src = {p: s for p, s in db.execute("SELECT path, source FROM images")}
src.update((p, s) for p, s in db.execute("SELECT path, source FROM rejects"))


def group_of(path):
    m = json.loads(meta.get(path) or "{}")
    return m.get("url") or m.get("sub") or src.get(path)


# live images only: what a rule could still retire. `rejects` holds 639k rows
# from the old automatic reasons (unsplit sheets, too small, blank), so
# counting it here would size a group by work already done.
size = collections.Counter({g: n for g, n in db.execute(
    "SELECT coalesce(json_extract(meta, '$.url'), json_extract(meta, '$.sub'), source),"
    " count(*) FROM images GROUP BY 1")})
retired = collections.Counter({g: n for g, n in db.execute(
    "SELECT coalesce(json_extract(meta, '$.url'), json_extract(meta, '$.sub'), source),"
    " count(*) FROM rejects GROUP BY 1")})

agg = collections.defaultdict(collections.Counter)
for v, ok in db.execute(
        "SELECT p.value, v.ok FROM image_probes p"
        " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
        " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%' GROUP BY p.image_id", (suspects.ATTR,)):
    c = json.loads(v)
    g = group_of(c["path"]) if c.get("path") else None
    st = c.get("stratum", "?")
    b = "random" if "random" in st else "top" if st.endswith(":top") else "other"
    agg[g][b + ("_r" if ok == 0 else "_n")] += 1


def line(g, c):
    rn, tn = c["random_r"] + c["random_n"], c["top_r"] + c["top_n"]
    ci = binomtest(c["random_r"], rn).proportion_ci() if rn else None
    allr = sum(v for k, v in c.items() if k.endswith("_r"))
    return (f"  {str(g)[-54:]:<56} {c['random_r']:>2}/{rn:<3}"
            + (f" [{ci.low:.2f}, {ci.high:.2f}]" if ci else "  " * 7)
            + f" {c['top_r']:>3}/{tn:<4} {allr:>3}/{sum(c.values()):<4}"
            f" {size[g]:>8,} {retired[g]:>8,}")


print(f"{len(agg)} groups over {sum(sum(c.values()) for c in agg.values())} answered cards\n")
print(f"  {'group':<56} {'random (unbiased)':<20} {'top':<8} {'all':<8}"
      f" {'live':>8} {'retired':>8}")
for g, c in sorted(agg.items(), key=lambda kv: -(kv[1]["random_r"] + kv[1]["random_n"])):
    if g is not None and sum(c.values()) >= MIN:
        print(line(g, c))
print(line(None, agg[None]) + "   <- cards drawn before the snapshot carried a path")

rand = collections.Counter()
for c in agg.values():
    rand["r"] += c["random_r"]
    rand["n"] += c["random_r"] + c["random_n"]
ci = binomtest(rand["r"], rand["n"]).proportion_ci()
print(f"\nevery random card: {rand['r']}/{rand['n']} rejected [{ci.low:.3f}, {ci.high:.3f}]"
      f" - the corpus-wide share, {int(ci.low * 1.41e6):,} to {int(ci.high * 1.41e6):,} images")

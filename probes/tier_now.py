"""§ 12c re-run on today's pending set (entry 8's decision number).

§ 12c measured 58.0% tier >=1 over a 484,593-row pending set. Entry 31 has
since added 192,128 lpc cells with no caption of any kind (§ 14ag), and their
tier was never measured - so the share that decides how much of `attrs`'
remaining days entry 8 can cut is unknown until it is asked again. Broken out
by source, because that is the half that changed.
"""
import collections, sys
from pad import db as padb, attrs, bench, variants

d = padb.connect()
rows = d.execute(
    "SELECT id, source, width, height, pixel_scale FROM images"
    " WHERE NOT EXISTS (SELECT 1 FROM captions c WHERE c.image_id = images.id"
    "                   AND c.model = 'merged')"
    "   AND " + variants.not_inherited("images") +
    "   AND id IN (SELECT image_id FROM captions WHERE model != 'merged')"
).fetchall()
print(f"{len(rows)} pending", flush=True)

caps = collections.defaultdict(dict)
n = 0
for iid, m, t in d.execute(
        "SELECT image_id, model, text FROM captions"
        " WHERE model IN ('florence2','wd-tagger','dataset','qwen3-vl')"):
    caps[iid][m] = t or ""
    n += 1
    if n % 500_000 == 0:
        print(f"  {n} caption rows", flush=True)
print(f"{n} caption rows over {len(caps)} images", flush=True)

def tier(r):
    c = caps.get(r["id"])
    if not c:
        return None
    order = attrs.rank(max(r["width"], r["height"]) // max(1, r["pixel_scale"] or 1))
    top = min(c, key=lambda m: order.index(m) if m in order else len(order))
    return bench.agreement(c[top], [t for m, t in c.items() if m != top])

hist = collections.Counter()
bysrc = collections.defaultdict(collections.Counter)
for i, r in enumerate(rows):
    t = tier(r)
    hist[t] += 1
    bysrc[r["source"]][t] += 1
    if (i + 1) % 100_000 == 0:
        print(f"  tiered {i+1}", flush=True)

tot = len(rows)
print(f"\n{'tier':>6} {'rows':>9} {'share':>7}")
for k in sorted(hist, key=lambda x: (x is None, x)):
    print(f"{str(k):>6} {hist[k]:>9} {hist[k]/tot:>7.1%}")
t0 = hist[0]
t1 = sum(v for k, v in hist.items() if k is not None and k >= 1)
print(f"\ntier 0    {t0:>9} {t0/tot:>7.1%}   merge worth +0.111 [+0.065,+0.155]")
print(f"tier >=1  {t1:>9} {t1/tot:>7.1%}   merge worth +0.023 [-0.034,+0.079]")

RATE = 127.0  # measured 2026-09-07, 39 chunks, card at 100%/192W
print(f"\nat {RATE:.0f} rows/min: all {tot/RATE/1440:.2f}d,"
      f" tier 0 only {t0/RATE/1440:.2f}d, cut saves {t1/RATE/1440:.2f}d")

print(f"\n{'source':<28}{'rows':>9}{'tier>=1':>9}{'share':>8}")
for s, c in sorted(bysrc.items(), key=lambda kv: -sum(kv[1].values()))[:15]:
    n_s = sum(c.values())
    ge1 = sum(v for k, v in c.items() if k is not None and k >= 1)
    print(f"{str(s):<28}{n_s:>9}{ge1:>9}{ge1/n_s:>8.1%}")

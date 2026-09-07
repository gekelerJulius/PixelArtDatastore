"""Can a group's few human labels stand in for the whole group?

The question entry 34 asks: "every LPC sprite I have seen is non-dithered" is a
rule, and a rule has a measurable error rate. For every grouping key the store
can express - provenance, metadata, palette size, automated tags, facets - this
scores leave-one-out majority propagation: predict a labelled image's answer from
the *other* labels in its group, and report accuracy against the global majority
on the same rows.

Only rows drawn by the unbiased § 2c hash count in the denominator. `dither`'s
score-first and balanced decks oversample dithered images *within* a group, so a
per-group positive rate read off them is not the group's - they may fit a rule,
they may not score one.
"""
import collections
import json
import sys
from datetime import datetime

from scipy.stats import binomtest

from pad import db as dbmod

CUT = datetime(2026, 9, 7, 13, 50).timestamp()   # dither's deck went score-first

# (image_id, group) for the labelled ids. `{ids}` is substituted; the same SQL
# with a corpus-wide filter is reused below for the payoff count.
KEYS = {
    "source":        "SELECT i.id, i.source FROM images i WHERE {w}",
    "author":        "SELECT i.id, i.source||'/'||json_extract(i.meta,'$.author')"
                     " FROM images i WHERE json_extract(i.meta,'$.author') IS NOT NULL AND {w}",
    "sub":           "SELECT i.id, json_extract(i.meta,'$.sub') FROM images i"
                     " WHERE json_extract(i.meta,'$.sub') IS NOT NULL AND {w}",
    "dataset":       "SELECT i.id, json_extract(i.meta,'$.dataset') FROM images i"
                     " WHERE json_extract(i.meta,'$.dataset') IS NOT NULL AND {w}",
    "category":      "SELECT i.id, i.source||'/'||json_extract(i.meta,'$.category')"
                     " FROM images i WHERE json_extract(i.meta,'$.category') IS NOT NULL AND {w}",
    "family(meta)":  "SELECT i.id, json_extract(i.meta,'$.family') FROM images i"
                     " WHERE json_extract(i.meta,'$.family') IS NOT NULL AND {w}",
    "gt_class":      "SELECT i.id, json_extract(i.meta,'$.gt_class') FROM images i"
                     " WHERE json_extract(i.meta,'$.gt_class') IS NOT NULL AND {w}",
    "license":       "SELECT i.id, json_extract(i.meta,'$.license') FROM images i"
                     " WHERE json_extract(i.meta,'$.license') IS NOT NULL AND {w}",
    "format":        "SELECT i.id, i.format FROM images i WHERE {w}",
    "pixel_scale":   "SELECT i.id, 'x'||min(i.pixel_scale,8) FROM images i WHERE {w}",
    "has_alpha":     "SELECT i.id, 'a'||i.has_alpha FROM images i WHERE {w}",
    "palette":       "SELECT i.id, 'c'||min(15, cast(log2(coalesce(i.true_colors,"
                     " i.n_colors)) AS int)) FROM images i WHERE {w}",
    "size":          "SELECT i.id, 's'||min(11, cast(log2(max(1, coalesce(i.native_w,"
                     " i.width) * coalesce(i.native_h, i.height))) / 2 AS int))"
                     " FROM images i WHERE {w}",
    "aspect":        "SELECT i.id, 'r'||cast(round(log2(1.0*coalesce(i.native_w,i.width)"
                     " / coalesce(i.native_h,i.height))) AS int) FROM images i WHERE {w}",
    "sheet_of":      "SELECT i.id, 'sheet'||json_extract(i.meta,'$.sheet_of') FROM images i"
                     " WHERE json_extract(i.meta,'$.sheet_of') IS NOT NULL AND {w}",
    "variant":       "SELECT i.id, 'v'||i.variant_id FROM images i"
                     " WHERE i.variant_id IS NOT NULL AND {w}",
    "group":         "SELECT i.id, 'g'||i.group_id FROM images i"
                     " WHERE i.group_id IS NOT NULL AND {w}",
    "style":         "SELECT f.image_id, 'st:'||f.style FROM image_facets f JOIN images i"
                     " ON i.id=f.image_id WHERE f.style IS NOT NULL AND {w}",
    "medium":        "SELECT f.image_id, 'md:'||f.medium FROM image_facets f JOIN images i"
                     " ON i.id=f.image_id WHERE f.medium IS NOT NULL AND {w}",
    "perspective":   "SELECT f.image_id, 'pv:'||f.perspective FROM image_facets f JOIN images i"
                     " ON i.id=f.image_id WHERE f.perspective IS NOT NULL AND {w}",
    "setting":       "SELECT f.image_id, 'se:'||f.setting FROM image_facets f JOIN images i"
                     " ON i.id=f.image_id WHERE f.setting IS NOT NULL AND {w}",
    # multi-valued: an image is in as many groups as it has tags
    "meta tag":      "SELECT i.id, 'mt:'||j.value FROM images i, json_each(i.meta,'$.tags') j"
                     " WHERE {w}",
    "collection":    "SELECT i.id, 'co:'||j.value FROM images i,"
                     " json_each(i.meta,'$.collections') j WHERE {w}",
    "object tag":    "SELECT t.image_id, 'ob:'||t.tag FROM image_tags t JOIN images i"
                     " ON i.id=t.image_id WHERE t.kind='object' AND {w}",
}

MIN_LAB = 5     # below this the bound is wider than any rate it could rule out
LOW = 0.90      # the propagation gate: 95% sure the group is >= 90% one value
db = dbmod.connect()

lab = collections.defaultdict(dict)
at = {}
for r in db.execute("SELECT image_id, attr, value, at FROM attributes"
                    " WHERE attr NOT LIKE '%@%' AND value <> 'unclear'"):
    lab[r["attr"]][r["image_id"]] = r["value"]
    at[(r["attr"], r["image_id"])] = r["at"]
allids = sorted({i for d in lab.values() for i in d})
IDS = ",".join(map(str, allids))

MEMB = {}
for name, sql in KEYS.items():
    MEMB[name] = pairs = collections.defaultdict(set)
    for i, g in db.execute(sql.format(w=f"i.id IN ({IDS})")):
        if g is not None:
            pairs[str(g)].add(i)
    print(f"{name:14s} {len(pairs):6d} groups over the labelled set", file=sys.stderr)

# wd-tagger's tags are a comma-joined string, not json: quotes in a tag make
# json_each choke on the string built around them, so it splits here instead.
MEMB["wd tag"] = pairs = collections.defaultdict(set)
for i, t in db.execute(f"SELECT image_id, text FROM captions WHERE model='wd-tagger'"
                       f" AND text<>'' AND image_id IN ({IDS})"):
    for tag in t.split(", "):
        pairs["wd:" + tag.strip()].add(i)
print(f"{'wd tag':14s} {len(pairs):6d} groups over the labelled set", file=sys.stderr)


def cp_low(k, n, conf=0.95):
    """One-sided Clopper-Pearson lower bound on k/n. 20 of 20 is not 1.0, it is
    0.86 - which is the whole question: how many labels does a group need before
    "all of them were X" is a statement about the group and not about the draw."""
    return binomtest(k, n).proportion_ci(confidence_level=1 - 2 * (1 - conf)).low


print("\nA clean sweep certifies this much purity (one-sided 95%):")
print("   " + "  ".join(f"{n}/{n}->{cp_low(n, n):.2f}" for n in
                        (5, 10, 13, 20, 29, 40, 59, 80, 120)))

CORPUS = "i.clean_path IS NOT NULL"
SIG = 0.01      # per-group, and the group count is printed so it can be corrected

for attr, answers in sorted(lab.items()):
    # `dither`'s score-first and balanced decks oversample dithered rows inside
    # every group they touch, so they cannot vote on a group's rate either. The
    # other three attributes are drawn by the § 2c hash throughout.
    ev = {i: v for i, v in answers.items()
          if attr != "dither" or at[(attr, i)] < CUT}
    tot = collections.Counter(ev.values())
    top, ntop = tot.most_common(1)[0]
    p0 = ntop / len(ev)
    print(f"\n\n######## {attr}: {len(ev)} unbiased labels {dict(tot)}"
          f"  corpus rate '{top}' {p0:.3f}")
    print(f"   a group is only worth propagating if its bound clears {p0:.3f} -"
          f" saying '{top}' everywhere is already that good")
    for name, groups in MEMB.items():
        out = []
        for g, mem in groups.items():
            got = [ev[j] for j in mem if j in ev]
            if len(got) < MIN_LAB:
                continue
            k = sum(v == top for v in got)
            out.append((binomtest(k, len(got), p0).pvalue, cp_low(k, len(got)),
                        k, len(got), g))
        if not out:
            continue
        out.sort()
        sig = [r for r in out if r[0] < SIG]
        names = ",".join("'" + g.replace("'", "''") + "'"
                         for *_, g in (sig or out)[:8])
        rows, sql = {}, KEYS.get(name)
        if sql and names:
            rows = {str(g): n for g, n in db.execute(
                f"WITH x(id, g) AS ({sql.format(w=CORPUS)})"
                f" SELECT g, count(*) FROM x WHERE g IN ({names}) GROUP BY g")}
        print(f"\n-- {name}: {len(out)} groups with >= {MIN_LAB} labels,"
              f" {len(sig)} differ from the corpus rate at p < {SIG}")
        for pv, low, k, n, g in (sig or out)[:8]:
            print(f"   {g[:36]:36s} {k:3d}/{n:<3d} = {k/n:.2f} '{top[:14]}'"
                  f"  lb {low:.2f}  p {pv:.4f}  corpus {rows.get(g, 0):8d}")

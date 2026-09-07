"""Entry 8's last blocker: does skipping the merge damage the text vectors?

§ 12b priced the caption half - on tier >=1 the merge adds +0.023 [-0.034,
+0.079] over the top-ranked single caption, a CI through zero. Entry 8 then
parked on the one thing that measurement does not cover: `embed-text` embeds
the `merged` caption, so a skipped row would carry a captioner's raw text into
`emb_text`, and nothing had asked what that costs.

It is free to ask, because `align` already stores cos(image, caption) for every
single source. Only cos(image, merged) is missing, and that is one text forward
over the sample. Paired per image, on the rows the cut would actually take.
"""
import collections, sys
import numpy as np
from scipy.stats import wilcoxon
from pad import db as dbmod, align, attrs, bench, embed

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
# the pooled number is a composition artifact twice over: by id it is all
# `dataset`, hash-ordered it is 79% hf:lpc-4view. The cut is 84.7%
# reddit:PixelArt, so that population gets asked on its own.
SRC = sys.argv[2] if len(sys.argv) > 2 else None
SINGLE = ("florence2", "wd-tagger", "dataset", "qwen3-vl")
d = dbmod.connect()

rows = d.execute(
    "SELECT i.id, i.width, i.height, i.pixel_scale, c.text AS merged"
    "  FROM images i JOIN captions c ON c.image_id = i.id AND c.model='merged'"
    " WHERE i.id IN (SELECT image_id FROM emb_image)"
    + (" AND i.source = :src" if SRC else "")
    # a seeded hash order, not `ORDER BY i.id`: by id the first rows are one
    # source, and the first run of this returned 3,279 rows of which every
    # single one had `dataset` as its top caption - a population that is 0% of
    # the reddit:PixelArt rows the cut would actually take.
    + " ORDER BY (i.id * 2654435761) % 1000003 LIMIT :lim",
    {"lim": N * 4, "src": SRC}).fetchall()
caps = collections.defaultdict(dict)
ids = [r["id"] for r in rows]
q = ",".join(map(str, ids))
for iid, m, t in d.execute(f"SELECT image_id, model, text FROM captions"
                           f" WHERE image_id IN ({q}) AND model!='merged'"):
    caps[iid][m] = t or ""
cosr = {(r[0], r[1]): r[2] for r in d.execute(
    f"SELECT image_id, source, cos FROM align WHERE image_id IN ({q})")}

def top_of(r):
    c = {m: t for m, t in caps[r["id"]].items() if m in SINGLE}
    if not c:
        return None, None
    order = attrs.rank(max(r["width"], r["height"]) // max(1, r["pixel_scale"] or 1))
    top = min(c, key=lambda m: order.index(m) if m in order else len(order))
    return top, bench.agreement(c[top], [t for m, t in c.items() if m != top])

use = []
for r in rows:
    top, tier = top_of(r)
    if tier is None or tier < 1:
        continue
    if cosr.get((r["id"], top)) is None:
        continue
    use.append((r, top))
    if len(use) >= N:
        break
print(f"{len(use)} tier>=1 rows with a merged caption and a scored top source",
      flush=True)

# the merged caption through align's own pipeline, so the two cosines differ
# only in the text: same text tower, same first-sentence rule.
phr = [align.phrase("merged", r["merged"]) for r, _ in use]
uniq = sorted(set(phr))
print(f"{len(uniq)} distinct phrases to encode", flush=True)
vec = dict(zip(uniq, embed.query_text(uniq, align.MODEL)))
img = {r[0]: np.frombuffer(r[1], np.float32) for r in d.execute(
    f"SELECT image_id, embedding FROM emb_image WHERE image_id IN"
    f" ({','.join(str(r['id']) for r, _ in use)})")}

m = np.array([float(img[r["id"]] @ vec[p]) for (r, _), p in zip(use, phr)])
s = np.array([cosr[(r["id"], top)] for r, top in use])
dif = m - s
boot = np.array([np.mean(np.random.choice(dif, len(dif))) for _ in range(5000)])
print(f"\ncos(image, text), paired over {len(dif)} tier>=1 images")
print(f"  merged      {m.mean():.4f}   p50 {np.median(m):.4f}")
print(f"  top single  {s.mean():.4f}   p50 {np.median(s):.4f}")
print(f"  difference  {dif.mean():+.4f}  [{np.percentile(boot,2.5):+.4f},"
      f" {np.percentile(boot,97.5):+.4f}]  wilcoxon p={wilcoxon(m, s).pvalue:.2e}")
print(f"  merged higher on {(dif > 0).mean():.1%} of rows")
print(f"\nper top source:")
for src in SINGLE:
    k = [i for i, (_, t) in enumerate(use) if t == src]
    if len(k) < 20:
        continue
    print(f"  {src:<12} n={len(k):5d}  merged {m[k].mean():.4f}"
          f"  single {s[k].mean():.4f}  diff {dif[k].mean():+.4f}")

print("\nper corpus source:")
srcs = {r[0]: r[1] for r in d.execute(
    f"SELECT id, source FROM images WHERE id IN"
    f" ({','.join(str(r['id']) for r, _ in use)})")}
by = collections.defaultdict(list)
for i, (r, _) in enumerate(use):
    by[srcs[r["id"]]].append(i)
for src, k in sorted(by.items(), key=lambda kv: -len(kv[1]))[:8]:
    if len(k) < 20:
        continue
    print(f"  {src:<24} n={len(k):5d}  diff {dif[k].mean():+.4f}"
          f"  merged higher on {(dif[k] > 0).mean():.1%}")

"""Where clean's time goes on the pending backlog, by image class and phase.

Times each phase of `clean._restore_to` (restore, the fused `_derive`, and the
write) on a random sample of pending live rows, one process, so shares hold
even on a loaded machine. Written for the palette-recovery decision
(2026-09-23): palette work was 0.5% of the backlog's clean time.
"""
import collections, os, random, sys, tempfile, time

from pad import clean, db as dbm, features, groups, pixels, variants

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
db = dbm.connect()
ids = [r[0] for r in db.execute(
    "SELECT id FROM images TABLESAMPLE SYSTEM (1) WHERE clean_path IS NULL"
    " AND state='live' LIMIT 20000").fetchall()]
random.seed(0)
ids = random.sample(ids, min(N, len(ids)))
rows = db.execute("SELECT id, path, source FROM images WHERE id = ANY(?)", (ids,)).fetchall()

T = collections.defaultdict(float)
def wrap(mod, name, label=None):
    f = getattr(mod, name)
    def timed(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            T[label or name] += time.perf_counter() - t
    setattr(mod, name, timed)

wrap(features, "fit", "decode+fit")
wrap(features, "pixel_scale")
for n in ("_detect", "_colours", "recover_palette", "refine", "quantize", "keyframes",
          "montage", "_save"):
    wrap(clean, n)
wrap(pixels, "of_image", "stats")
wrap(variants, "signature_of", "signature")
wrap(groups, "geometry", "sheet")

tmp = tempfile.mkdtemp(dir="/dev/shm")
by = collections.defaultdict(lambda: [0, 0.0])
t0 = time.perf_counter()
for r in rows:
    t = time.perf_counter()
    id_, info, err = clean._restore_to((r["id"], r["path"], os.path.join(tmp, "x"), r["source"]))
    if err is not None or info is None:
        continue
    for f in os.listdir(tmp):
        os.unlink(os.path.join(tmp, f))
    px = info["native_w"] * info["native_h"] * info["scale"] ** 2
    cls = ("lossy" if info["was_lossy"] else "lossless") + (">1M" if px > 1e6 else "<=1M") \
        + (" grid" if info["scale"] > 1 else "") + (" noop" if info["noop"] else "")
    by[cls][0] += 1; by[cls][1] += time.perf_counter() - t
tot = time.perf_counter() - t0
n = sum(b[0] for b in by.values())
print(f"{n} rows, {tot:.1f}s, {tot / n * 1000:.0f} ms/row")
for k, (c, s) in sorted(by.items(), key=lambda x: -x[1][1]):
    print(f"  {k:26s} n={c:4d} {s:7.1f}s ({s / tot:5.1%}) {s / c * 1000:6.0f} ms/row")
for k, v in sorted(T.items(), key=lambda x: -x[1]):
    print(f"  {k:16s} {v:7.1f}s ({v / tot:5.1%})")

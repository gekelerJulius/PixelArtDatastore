"""Entry 22's dry run: does `--redo` fix a real row, in place, on the real store?

The unit tests pin the mechanism against a stub. This asks the question the
3.8h pass is actually for, on rows § 14l says are wrong: take identical-pixel
pairs (equal `pix_sha`, so their stored cosine must be 1.0), re-embed *one*
member through `run_images(redo=...)`, and read the pair's cosine again.

Nothing is deleted and nothing outside the chosen ids is touched, so this is
safe to run against a live pipeline.
"""
import sys, numpy as np
sys.path.insert(0, ".")
from pad import db, embed

d = db.connect()
# "does this id have a vector" is deliberately NOT in the SQL. Each
# `IN (SELECT image_id FROM emb_image)` builds a transient index over 845,414
# vec0 rows, and two of them beside a self-join ran past ten minutes with no
# output. The join alone is `SCAN a` + `SEARCH b USING idx_pix_sha`, which is
# cheap; the vector lookup is then a primary-key hit per candidate. Same shape
# as § 13c, on the virtual table this time.
pairs = d.execute("""
    SELECT a.id, b.id FROM images a JOIN images b
      ON a.pix_sha = b.pix_sha AND a.id < b.id
    WHERE a.pix_sha IS NOT NULL AND a.clean_path IS NOT NULL
      AND b.clean_path IS NOT NULL
    LIMIT 4000""").fetchall()
print(f"{len(pairs)} identical-pixel pairs", flush=True)

def vec(i):
    r = d.execute("SELECT embedding FROM emb_image WHERE image_id=?", (i,)).fetchone()
    return np.frombuffer(r[0], np.float32) if r else None

cos = {}
for x, y in pairs:
    a, b = vec(x), vec(y)
    if a is not None and b is not None:
        cos[(x, y)] = float(a @ b)
print(f"{len(cos)} of them have both vectors", flush=True)
bad = sorted([p for p, c in cos.items() if c < 0.99], key=lambda p: cos[p])
print(f"{len(bad)} of {len(cos)} below cos 0.99 ({len(bad)/max(len(cos),1):.1%})"
      f" - § 14l measured 10.0%")
if not bad:
    sys.exit("nothing to repair in this sample")

# repair both members of the worst 20 pairs, one id at a time through the real
# entry point, and re-read. `where` keeps the blast radius to these rows.
ids = sorted({i for p in bad[:20] for i in p})
print(f"re-embedding {len(ids)} rows through run_images(redo=...)")
n_before = d.execute("SELECT count(*) FROM emb_image").fetchone()[0]
for done, total, last in embed.run_images(
        d, batch=16, where=f"id IN ({','.join(map(str, ids))})", redo=0):
    pass
n_after = d.execute("SELECT count(*) FROM emb_image").fetchone()[0]
print(f"emb_image rows {n_before} -> {n_after}  (must be equal)")

after = {p: float(vec(p[0]) @ vec(p[1])) for p in bad[:20]}
fixed = sum(1 for p, c in after.items() if c >= 0.999)
print(f"\n{'pair':>22}  {'before':>8}  {'after':>8}")
for p in bad[:8]:
    print(f"{str(p):>22}  {cos[p]:8.4f}  {after[p]:8.4f}")
print(f"\n{fixed} of {len(after)} pairs now >= 0.999"
      f"  (min after {min(after.values()):.4f})")

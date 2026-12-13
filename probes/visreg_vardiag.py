import sys, numpy as np, time
sys.path.insert(0, ".")
from pad import bench, db, dupes, viscache, visreg
c = db.connect(); cache = viscache.Cache()
ids, _, _, fam, _ = bench.evalset(c, 5000, source="variants")
ids = np.array(ids); fam = np.asarray(fam)
kind = dict(c.execute(f"SELECT m.image_id, g.kind FROM membership m JOIN groups g ON g.id=m.group_id WHERE g.kind IN ('variant','copy','animation') AND m.image_id IN ({','.join(map(str,ids))})").fetchall())
j = np.searchsorted(cache.ids, ids).clip(0, len(cache)-1); ok = (cache.ids[j]==ids)&(cache.hw[j,0]>0)
ids, fam, j = ids[ok], fam[ok], j[ok]
# same g1 input? -> identical pixels must give identical vectors
h = {}
for r, i in zip(j, ids):
    idx, pal, _ = cache.get(r); h[i] = hash(viscache.g1(idx, pal).tobytes())
model, dev = visreg.load(sys.argv[1], "cpu"); t = time.time()
V = visreg.vectors(model, dev, cache, j, batch=128, workers=4).astype(np.float32); print(f"{len(j)} in {time.time()-t:.0f}s")
V /= np.linalg.norm(V, axis=1, keepdims=True)
sid, sv = dupes.vectors(c, device="cpu", where=f"image_id IN ({','.join(map(str,ids))})")
okS = np.isin(ids, sid); S = sv.numpy().astype(np.float32)[np.searchsorted(sid, ids).clip(0,len(sid)-1)]; S /= np.linalg.norm(S,axis=1,keepdims=True)
for name, X in (("siglip2", S), ("visreg", V)):
    sim = X @ X.T; np.fill_diagonal(sim, -9)
    same = fam[:,None]==fam[None,:]; np.fill_diagonal(same, False)
    iu = np.triu_indices(len(X),1)
    pos, neg = sim[iu][same[iu]], sim[iu][~same[iu]]
    print(name, "pos cos p10/50", np.percentile(pos,[10,50]).round(3), "neg p50/p99/p99.9", np.percentile(neg,[50,99,99.9]).round(3))
    t1 = same[np.arange(len(X)), sim.argmax(1)]
    for k in ("variant","copy","animation"):
        m = np.array([kind.get(i)==k for i in ids]); print(f"  {k:9} n={m.sum()} top1={t1[m].mean():.3f}")
    eqg = np.array([[h[a]==h[b] for b in ids] for a in ids[:0]])
# identical-input pairs
pairs = [(a,b) for a in range(len(ids)) for b in range(a+1,len(ids)) if fam[a]==fam[b] and h[ids[a]]==h[ids[b]]]
print("same-family pairs with identical G1:", len(pairs), "their visreg cos min", min((V[a]@V[b] for a,b in pairs), default=None))
print("frac of all images whose G1 input is shared with a different family:", np.mean([sum(h[x]==h[i] for x in ids) > (fam==f).sum()  for i,f in zip(ids[:300],fam[:300])]))

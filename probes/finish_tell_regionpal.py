"""Kill-gate: does the pixel critic read colours-per-region? In each TxT tile keep the commonest colours covering FRAC
of its pixels, remap the rest to the nearest kept colour (RGB). SRC draws -> DST/samples.npz."""
import sys, os
import numpy as np
def fix(a, T, frac):
    a = a.copy()
    for y in range(0, a.shape[0], T):
        for x in range(0, a.shape[1], T):
            q = a[y:y+T, x:x+T]
            cols, inv, cnt = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True)
            o = np.argsort(-cnt); keep = o[:np.searchsorted(np.cumsum(cnt[o]) / cnt.sum(), frac) + 1]
            d = ((cols[:, None].astype(int) - cols[keep][None].astype(int)) ** 2).sum(-1)
            a[y:y+T, x:x+T] = cols[keep][d.argmin(1)][inv.ravel()].reshape(q.shape)
    return a
src, dst, T, frac = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
z = np.load(f"{src}/samples.npz", allow_pickle=True)
pal = [fix(np.asarray(a)[..., :3], T, frac) for a in z["pal"]]
os.makedirs(dst, exist_ok=True)
np.savez(f"{dst}/samples.npz", pal=np.array(pal, dtype=object))
loc = [np.median([len(np.unique(b[y:y+64, x:x+64].reshape(-1, 3), axis=0)) for y in range(0, b.shape[0]-63, 64) for x in range(0, b.shape[1]-63, 64)] or [0]) for b in pal]
print(f"T{T} f{frac}: changed {np.mean([(np.asarray(a)[..., :3] != b).any(-1).mean() for a, b in zip(z['pal'], pal)]):.4f}  local64 p50 {np.median(loc):.1f}")

"""Kill-gate for a finish fix: a pixel whose colour none of its 8 neighbours shares takes the neighbours' commonest
colour. Writes SRC's draws, fixed, to DST/samples.npz (key pal) for critic_heldout."""
import sys, os
import numpy as np
def fix(a, it=1):
    a = a.copy()
    for _ in range(it):
        p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
        H, W = a.shape[:2]
        nb = [p[1+dy:H+1+dy, 1+dx:W+1+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
        alone = ~np.any([(n == a).all(-1) for n in nb], 0)
        votes = np.array([[(n == m).all(-1) for n in nb] for m in nb]).sum(1)  # (8, H, W): how many neighbours share each neighbour's colour
        best = np.take_along_axis(np.stack(nb), votes.argmax(0)[None, ..., None].repeat(3, -1), 0)[0]
        a = np.where(alone[..., None], best, a)
    return a
src, dst = sys.argv[1:3]
z = np.load(f"{src}/samples.npz", allow_pickle=True)
pal = [fix(np.asarray(a)[..., :3]) for a in z["pal"]]
os.makedirs(dst, exist_ok=True)
np.savez(f"{dst}/samples.npz", pal=np.array(pal, dtype=object))
ch = [((np.asarray(a)[..., :3] != b).any(-1)).mean() for a, b in zip(z["pal"], pal)]
print(f"pixels changed mean {np.mean(ch):.4f}")

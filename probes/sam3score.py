"""Read sam3probe.json two ways, because AUC alone would misread this model.

SAM3 answers bimodally - it finds the thing or returns nothing - so the
continuous AUC entry 5 uses for the cosine verifier is not the comparable
number on its own; a hit rate at a threshold is. And it is reported to lose
sprites below ~24px native, which is exactly the slice the `opus` set
over-samples (docs/measured/captioners.md § 2c), so a pooled figure would hide the
answer. Both observations are the user's, from the web demo.
"""
import json, sys
import numpy as np
sys.path.insert(0, "/home/juli/PycharmProjects/PixelArtDatastore")
from pad import db as padb

r = json.load(open(sys.argv[1]))["rows"]
d = padb.connect()
# native art size, not file size: a 32px sprite stored at 8x is still 32px of
# information, and pixel_scale is what already knows that per row.
size = {i: n for i, n in d.execute(
    "SELECT id, max(width,height)/max(pixel_scale,1) FROM images WHERE id IN"
    f" ({','.join(str(x['id']) for x in r)})")}

n = np.array([size.get(x["id"], 0) for x in r])


def auc(a, b):
    if not len(a) or not len(b):
        return float("nan")
    return (np.greater.outer(a, b).sum() + .5 * np.equal.outer(a, b).sum()) / (len(a) * len(b))


# which head is the verifier, before asking how good it is. `cls` is the best
# query's text match and `score` is what post_process returns (cls * presence).
print(f"n={len(r)}   AUC by signal, true noun against a noun from another image")
for sig in ("presence", "cls", "score", "area"):
    t = np.array([x["t_" + sig] for x in r])
    f = np.array([x["f_" + sig] for x in r])
    print(f"  {sig:9} AUC={auc(t, f):.4f}  true p50={np.median(t):.4f}"
          f"  false p50={np.median(f):.4f}")

t = np.array([x["t_presence"] for x in r])
f = np.array([x["f_presence"] for x in r])
print("\npresence hit rate at a threshold (it is near-binary: 0.78 or 0.005)")
print(f"{'thr':>6} {'true':>7} {'false':>7} {'prec':>7}")
for thr in (.05, .1, .3, .5, .7, .9):
    a, b = (t >= thr).mean(), (f >= thr).mean()
    prec = a / (a + b) if a + b else float("nan")
    print(f"{thr:6.2f} {a:7.3f} {b:7.3f} {prec:7.3f}")

print("\nby native size (the reported failure mode is small sprites), presence @ .5")
print(f"{'bucket':>10} {'n':>5} {'AUC':>7} {'true':>7} {'false':>7}")
for lo, hi in ((0, 24), (24, 32), (32, 64), (64, 128), (128, 1 << 20)):
    m = (n >= lo) & (n < hi)
    if m.sum():
        lab = f"{lo}-{hi}" if hi < 1 << 20 else f"{lo}+"
        print(f"{lab:>10} {m.sum():5d} {auc(t[m], f[m]):7.4f}"
              f" {(t[m] >= .5).mean():7.3f} {(f[m] >= .5).mean():7.3f}")

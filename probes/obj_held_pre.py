"""Held cards against what model_x does to them: aspect squash, the
non-integer bilinear factor, alpha dropped, smallest piece in 16px tokens."""
import json, sys
import numpy as np
from PIL import Image
sys.path.insert(0, ".")
from pad import db as d, objects, caption
con = d.connect()
res = json.load(open(sys.argv[1]))
per, fair = res["per"], set(res["fair"])
ids = [int(i) for i in per["whole"]]
paths = dict(con.execute("SELECT id, coalesce(clean_path, path) FROM images WHERE id = ANY(?)", (ids,)).fetchall())
rows = []
for i in ids:
    f = objects._fixed(i) if objects._fixed(i).exists() else objects._dir() / f"{i}.png"
    lab = np.asarray(Image.open(f)).astype(np.int32)
    im = Image.open(paths[i]); W, H = im.size
    alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
    junk = 0.0
    if alpha:
        a = np.asarray(im.convert("RGBA"))
        z = a[..., 3] == 0
        junk = float((a[..., :3][z].max(1) > 0).mean()) if z.any() else 0.0
    fg = lab > 0
    areas = [(lab == k).sum() for k in range(1, lab.max() + 1)]
    big = [a for a in areas if a >= 0.02 * fg.sum()]
    k = max(1, -(-caption.MIN_PX // max(W, H)))
    tok = 640 * 640 / (lab.shape[0] * lab.shape[1]) / 256  # tokens per label pixel
    rows.append(dict(i=i, W=W, H=H, asp=max(W, H) / min(W, H), fac=640 / (max(W, H) * k), alpha=alpha, junk=junk,
                     n=len(big), small=min(big) * tok if big else 0, ok=per["whole"][str(i)], ok2=per["1280"][str(i)],
                     fair=i in fair))
json.dump(rows, open("scratchpad/held_pre.json", "w"))
def show(name, sel):
    s = [r for r in rows if sel(r)]
    if s: print(f"{name:34s} n={len(s):3d}  whole {sum(r['ok'] for r in s)/len(s):.2f}  1280 {sum(r['ok2'] for r in s)/len(s):.2f}")
show("all", lambda r: True)
for lo, hi in ((1, 1.05), (1.05, 1.5), (1.5, 3), (3, 99)): show(f"aspect {lo}-{hi}", lambda r: lo <= r["asp"] < hi)
show("downscaled (native >640)", lambda r: r["fac"] < 1)
show("upscaled non-integer", lambda r: r["fac"] > 1 and abs(r["fac"] - round(r["fac"])) > .01)
show("alpha", lambda r: r["alpha"]); show("alpha with junk RGB under a=0", lambda r: r["junk"] > 0.01)
show("no alpha", lambda r: not r["alpha"])
for lo, hi in ((1, 2), (2, 4), (4, 99)): show(f"pieces {lo}-{hi-1}", lambda r: lo <= r["n"] < hi)
for lo, hi in ((0, 4), (4, 16), (16, 64), (64, 1e9)): show(f"smallest piece {lo}-{hi} tokens", lambda r: lo <= r["small"] < hi)
print("native max side quartiles", np.percentile([max(r['W'], r['H']) for r in rows], [10, 25, 50, 75, 90]))

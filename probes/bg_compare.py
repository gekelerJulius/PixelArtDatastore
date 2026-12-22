"""Contact sheets on every f:bg card: detect, bg_proto, ToonOut, BiRefNet, proto AND ToonOut.
Reads <dir>/sal.npy from bg_models_cpu.py (§ 14fg).

    .venv/bin/python probes/bg_compare.py <dir>
"""
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "."); sys.path.insert(0, "probes")
from pad import db as d, bg
from bg_proto import fill
S = sys.argv[1]
sal = np.load(f"{S}/sal.npy", allow_pickle=True).item()
db = d.connect()
rows = db.execute("""SELECT DISTINCT ON (a.image_id) a.image_id, a.value, i.clean_path, i.was_lossy
  FROM answers a JOIN images i ON i.id=a.image_id WHERE a.task='f:bg' AND a.image_id = ANY(?)
  ORDER BY a.image_id, a.at DESC""", (list(sal),)).fetchall()
rows.sort(key=lambda r: (r[1] != "wrong", r[1]))
tiles = []
for i, v, p, lossy in rows:
    a = bg.open_rgba(p)
    kind, _, m0 = bg.detect(a, bool(lossy))
    m1 = m0 if kind == "alpha" else fill(a)[0]
    to, bi = sal[i]["toonout"] < 128, sal[i]["birefnet"] < 128
    ms = [("detect", m0), ("proto", m1), ("toonout", to), ("birefnet", bi), ("proto&toon", m1 & to)]
    pan = [np.asarray(bg.overlay(a, np.zeros_like(m0)).convert("RGB"))]
    for _, m in ms:
        o = np.asarray(bg.overlay(a, m).convert("RGB")); pan.append(o[:, o.shape[1] // 2 + 2:])
    pan[0] = pan[0][:, :pan[1].shape[1]]
    im = Image.fromarray(np.concatenate(pan, 1)); im.thumbnail((1200, 200), Image.NEAREST)
    t = Image.new("RGB", (1200, 218), (40, 40, 40)); t.paste(im, (0, 18))
    ImageDraw.Draw(t).text((4, 3), f"{i} {v} {kind}  |  " + "  ".join(f"{n} {m.mean():.2f}" for n, m in ms), fill=(255, 255, 0))
    tiles.append(t)
for s in range(0, len(tiles), 9):
    sh = Image.new("RGB", (1200, 218 * 9))
    for k, t in enumerate(tiles[s:s + 9]): sh.paste(t, (0, k * 218))
    sh.save(f"{S}/cmp{s // 9}.png")
print(len(tiles))

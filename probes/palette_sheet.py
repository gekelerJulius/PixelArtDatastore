"""Contact sheets behind § 14hz's by-eye read: owner-labelled pixel art and
taste 4-5 above 64 colours, whole image beside a native 50px crop at 4x (a
large image fitted to a tile hides its pixels). Rows of every state, as
`palette_rule`. `np.unique(axis=0)` is slow on the big files: ~10 min.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette_sheet.py <outdir>
"""
import sys, random, numpy as np
from PIL import Image, ImageDraw
from pad import db as dbmod
S = sys.argv[1]
db = dbmod.connect()
COL = "coalesce(i.true_colors, i.n_colors)"
Q = {"tpa": f"SELECT i.id, i.clean_path, i.path, {COL} c FROM images i WHERE i.human_medium='true pixel art' AND {COL}>64 ORDER BY c",
     "pa": f"SELECT i.id, i.clean_path, i.path, {COL} c FROM images i WHERE i.human_medium='pixel art' AND {COL}>64 ORDER BY c",
     "t5": f"SELECT i.id, i.clean_path, i.path, {COL} c FROM image_facts f JOIN images i ON i.id=f.image_id WHERE f.attr='pref' AND f.source='human' AND f.value='5' AND {COL}>64 ORDER BY c",
     "t4": f"SELECT i.id, i.clean_path, i.path, {COL} c FROM image_facts f JOIN images i ON i.id=f.image_id WHERE f.attr='pref' AND f.source='human' AND f.value='4' AND {COL}>64 ORDER BY c"}
N = {"tpa": 80, "pa": 40, "t5": 60, "t4": 40}
T = 200
def cell(r):
    im = Image.open(r["clean_path"] or r["path"]).convert("RGBA")
    a = np.asarray(im); op = a[a[..., 3] > 0][:, :3]
    u, n = np.unique(op.reshape(-1, 3), axis=0, return_counts=True) if len(op) else (np.zeros((0, 3)), np.zeros(0))
    n = np.sort(n)[::-1]; c95 = int(np.searchsorted(np.cumsum(n), .95 * n.sum()) + 1) if len(n) else 0
    semi = float(((a[..., 3] > 0) & (a[..., 3] < 255)).mean())
    bg = Image.new("RGBA", im.size, (40, 40, 40, 255)); bg.alpha_composite(im); im = bg.convert("RGB")
    w, h = im.size; k = max(1, T // max(w, h)) if max(w, h) <= T else None
    whole = im.resize((w * k, h * k), Image.NEAREST) if k else im.resize((max(1, w * T // max(w, h)), max(1, h * T // max(w, h))), Image.NEAREST)
    # native crop x4 from the centre: the whole image hides the pixels when it is large
    x, y = max(0, w // 2 - 25), max(0, h // 2 - 25)
    crop = im.crop((x, y, min(w, x + 50), min(h, y + 50))); crop = crop.resize((crop.width * 4, crop.height * 4), Image.NEAREST)
    c = Image.new("RGB", (2 * T + 6, T + 14), (0, 0, 0)); c.paste(whole, (0, 14)); c.paste(crop, (T + 6, 14))
    ImageDraw.Draw(c).text((1, 1), f"{r['id']} {w}x{h} col {r['c']} c95 {c95} semi {semi:.2f}", fill=(255, 255, 0))
    return c, (r["id"], w, h, r["c"], len(n), c95, round(semi, 3))
for g, q in Q.items():
    rows = db.execute(q).fetchall(); db.rollback()
    random.seed(0); pick = sorted(random.sample(rows, min(N[g], len(rows))), key=lambda r: r["c"])
    cells = []
    for r in pick:
        try: cells.append(cell(r))
        except Exception as e: print("skip", r["id"], e)
    for s in range(0, len(cells), 20):
        ch = cells[s:s + 20]; sh = Image.new("RGB", (4 * (2 * T + 10), 5 * (T + 18)), (20, 20, 20))
        for j, (c, _) in enumerate(ch): sh.paste(c, ((j % 4) * (2 * T + 10), (j // 4) * (T + 18)))
        sh.save(f"{S}/sheet_{g}_{s // 20}.png")
    print(g, len(rows), "rows,", len(cells), "shown; median c95", int(np.median([m[5] for _, m in cells])),
          "| c95<=32:", sum(m[5] <= 32 for _, m in cells), "c95<=64:", sum(m[5] <= 64 for _, m in cells))

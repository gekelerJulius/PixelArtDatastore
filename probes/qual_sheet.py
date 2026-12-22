import json, sys, numpy as np
from PIL import Image, ImageDraw
B = "scratchpad/student_bench"
arms = [("SANA raw", f"{B}/ft8615_raw/samples.npz", "ims"), ("hyb_w3", f"{B}/hyb_w3/samples.npz", "student"),
        ("sduo4h2", f"{B}/hyb_sduo4h2/samples.npz", "student"), ("sstart1 h1", f"{B}/sstart1_h1/samples.npz", "student"),
        ("Iris h18", "scratchpad/iris_palsample/s128_duo_18h_twin3/samples.npz", "pal")]
prompts = json.load(open("scratchpad/scene128/prompts.json"))
ims = [np.load(p, allow_pickle=True)[k] for _, p, k in arms]
idx = [int(a) for a in sys.argv[2:]]
H = 192
rows = []
for i in idx:
    tiles = []
    for col in ims:
        a = np.asarray(col[i]); im = Image.fromarray(a[..., :3] if a.ndim == 3 else a).convert("RGB")
        f = max(1, H // im.height); im = im.resize((im.width * f, im.height * f), Image.NEAREST)
        tiles.append(im)
    rows.append(tiles)
cw = [max(r[c].width for r in rows) for c in range(len(arms))]
rh = [max(t.height for t in r) + 14 for r in rows]
sheet = Image.new("RGB", (sum(cw) + 6 * len(arms), 16 + sum(rh)), (30, 30, 30))
d = ImageDraw.Draw(sheet)
x = 0
for c, (n, _, _) in enumerate(arms):
    d.text((x + 4, 2), n, fill=(255, 255, 0)); x += cw[c] + 6
y = 16
for r, i in zip(rows, idx):
    d.text((4, y), f"{i}: {prompts[i][0][:150]}", fill=(200, 200, 200)); x = 0
    for c, t in enumerate(r):
        sheet.paste(t, (x, y + 14)); x += cw[c] + 6
    y += max(t.height for t in r) + 14
sheet.save(sys.argv[1])

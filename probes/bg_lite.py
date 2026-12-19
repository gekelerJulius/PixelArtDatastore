"""Can a cheaper model stand in for ToonOut at 1024 (entry 106)? BiRefNet_lite
at 512 is ~12 h of card for the corpus against ToonOut's ~5 days (§ 14fg), so
it is scored before that pass is booked, on the CPU cores.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/bg_lite.py <sal.npy from bg_models_cpu.py>

Two yardsticks, both against ToonOut at 1024:
  * the 138 f:bg cards: IoU of the backdrop (P < 128) with ToonOut's, which
    carries ToonOut's own score on that deck (no right card broken, § 14fg);
  * the f:fg cards the owner called `right` on ToonOut's stored mask - the
    only human answer about a model backdrop - read as the share of those a
    challenger reproduces at IoU >= 0.9.
"""
import sys, time
import numpy as np
sys.path.insert(0, ".")
from pad import db as d, bg
import torch
from transformers import AutoModelForImageSegmentation

torch.set_num_threads(12)
ref = np.load(sys.argv[1], allow_pickle=True).item()
db = d.connect()
paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (list(ref),)).fetchall())
fg = dict(db.execute("""SELECT DISTINCT ON (a.image_id) a.image_id, a.value FROM answers a
  WHERE a.task='f:fg' ORDER BY a.image_id, a.at DESC""").fetchall())
fgp = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (list(fg),)).fetchall())

lite = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_lite", trust_remote_code=True).float().eval()
toon = bg.toonout().float()
arms = {"lite@512": (lite, 512), "lite@1024": (lite, 1024), "toonout@512": (toon, 512)}


def iou(a, b):
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


res = {k: [] for k in arms}
res["birefnet@1024"] = []
secs = {k: 0.0 for k in arms}
for n, (i, m) in enumerate(ref.items()):
    base = m["toonout"] < 128
    shape = base.shape
    res["birefnet@1024"].append(iou(base, m["birefnet"] < 128))
    for k, (mod, s) in arms.items():
        t = time.time()
        res[k].append(iou(base, bg.subject(mod, paths[i], shape, s) < 128))
        secs[k] += time.time() - t
    if n % 20 == 0:
        print(n, i, {k: f"{secs[k] / (n + 1):.1f}s" for k in arms}, flush=True)

print(f"\nf:bg cards, backdrop IoU against ToonOut@1024 ({len(ref)} cards):")
for k, v in res.items():
    v = np.array(v)
    print(f"  {k:14s} median {np.median(v):.3f}  mean {v.mean():.3f}  >=0.9 {(v >= .9).mean():.0%}  <0.5 {(v < .5).sum()}")

right = [i for i, v in fg.items() if v == "right"]
print(f"\nf:fg cards the owner called right on ToonOut@1024: {len(right)}")
for k, (mod, s) in arms.items():
    ok = [iou(bg.fg_mask(i), bg.subject(mod, fgp[i], bg.fg_mask(i).shape, s) < 128) for i in right]
    print(f"  {k:14s} {sum(x >= .9 for x in ok)}/{len(ok)} at IoU >= 0.9, median {np.median(ok):.3f}")

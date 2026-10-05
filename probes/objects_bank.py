"""The composite bank both entry-118 students train and are scored on:
exact alpha sprites laid out by `objects.compose` over held-out-by-hash
sprites and backdrops, `bg_distill`'s 20,000 real images with ToonOut@1024's
mask, and the 500 held-out composites (`VAL`) every cut is matched against.
One module, so every model meets the same 500 scenes (§ 14he).
"""
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, ".")

from pad import db as d, bg, objects

SMOKE = "--smoke" in sys.argv
N_VAL = 8 if SMOKE else 500
SIZE = 512
CACHE = Path("scratchpad/bg_distill_20000")   # probes/bg_distill.py's teacher masks
db = d.connect()


def bank(sql, n):
    """Ids split by hash: a tenth is held out, so a val composite's sprites
    and backdrop were never trained on. Ordered, or every run draws other
    sprites and the baseline moved 158 -> 191 -> 166 of the same 500."""
    ids = [r[0] for r in db.execute(sql + " ORDER BY 1 LIMIT ?", (n,)).fetchall()]
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (ids,)).fetchall())
    return ([(i, paths[i]) for i in ids if i % 10], [(i, paths[i]) for i in ids if not i % 10])


# alpha images that are pixel art and not on a deck: the pieces `islands` cut
# from them are right on 98 of 100 cards
SPR = bank("SELECT f.image_id FROM image_facts f JOIN images i ON i.id = f.image_id"
           " WHERE f.attr = 'bg:subject' AND f.source = 'alpha' AND i.state = 'live'"
           " AND i.clean_path IS NOT NULL AND hashint4(i.id::int # 7) % 20 = 0"
           " AND NOT EXISTS (SELECT 1 FROM image_facts c WHERE c.image_id = i.id AND c.attr = 'obj:card')"
           " AND EXISTS (SELECT 1 FROM image_facts m WHERE m.image_id = i.id AND m.attr = 'medium:pixel'"
           "   AND m.conf >= 0.5)", 400 if SMOKE else 60_000)
BACK = bank("SELECT image_id FROM image_facts WHERE attr = 'bg:scene' AND source = 'head' AND conf >= 0.9"
            " AND hashint4(image_id::int # 7) % 50 = 0", 100 if SMOKE else 5_000)
REAL = np.load(CACHE / "ids.npy")
T = np.load(CACHE / "teacher.npy", mmap_mode="r")
N_REAL = 20_000                     # bg_distill's split: the last 300 are held out
real_paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)",
                             ([int(i) for i in REAL],)).fetchall())
print(f"{len(SPR[0]):,} sprite files train / {len(SPR[1]):,} val, {len(BACK[0]):,} / {len(BACK[1]):,}"
      f" scenes, {N_REAL:,} real", flush=True)


def sprite(path):
    """(RGBA cropped to its subject, its pieces) or None. A file over 384px is
    a scene or a sheet too big to lay out several of."""
    a = bg.open_rgba(path)
    if max(a.shape[:2]) > 384 or min(a.shape[:2]) < 4:
        return None
    lab = objects.pieces(a[..., 3] > 0)
    if not lab.any():
        return None
    ys, xs = np.flatnonzero(lab.any(1)), np.flatnonzero(lab.any(0))
    box = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
    return a[box], lab[box]


def scene(path):
    a = bg.open_rgba(path)[..., :3]
    return a[:512, :512]


def composite(rng, split, b=None):
    """(model input, native instance labels). A quarter are one alpha file
    whole, with its own pieces - real sheets and lineups, real spacing - and
    the rest are 1-9 single-object sprites laid out by `compose`. `b` is a
    backdrop to use instead of a scene, flat or checker one."""
    spr, back = SPR[split], BACK[split]
    if b is None:
        b = scene(back[rng.integers(len(back))][1]) if rng.random() < 0.4 else None
    while True:
        if rng.random() < 0.25:
            s = sprite(spr[rng.integers(len(spr))][1])
            if s is None:
                continue
            im, inst = objects.compose([s[0]], rng, b, parts=[s[1]])
        else:
            n = int(rng.choice([1, 2, 2, 3, 3, 4, 5, 6, 8, 9]))
            got = []
            while len(got) < n:
                s = sprite(spr[rng.integers(len(spr))][1])
                if s is not None and s[1].max() == 1:      # one object, or it is not one sprite
                    got.append(s[0])
            im, inst = objects.compose(got, rng, b, panel=0.15)
        if max(inst.shape) <= 1024 and inst.any():
            return bg.model_x(im, SIZE), inst


val_rng = np.random.default_rng(10**9)
VAL = [composite(val_rng, 1) for _ in range(N_VAL)]
HELD = range(N_REAL, len(REAL)) if not SMOKE else range(N_REAL, N_REAL + 8)

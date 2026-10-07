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

from pad import db as d, bg, objects, pg

SMOKE = "--smoke" in sys.argv
N_VAL = 8 if SMOKE else 500
# EoMT-DINOv3 is built for 640 (its 40x40 token grid is fixed by the config);
# the composites are the same 500 scenes at either size, matched on the native grid
SIZE = int(next((a[7:] for a in sys.argv if a.startswith("--size=")), 640 if "--eomt" in sys.argv else 512))
# --pix: the input is `pix_x`'s, not `bg.model_x`'s. model_x's final BILINEAR
# squash was a non-integer factor on 200 of 241 held cards and stretched 92 of
# them, and the held cards it fails are the multi-piece ones (0.34 right with
# a piece under 64 tokens against 0.83 for one piece, probes/obj_held_pre.py)
PIX = "--pix" in sys.argv
GREY = 128      # what alpha = 0 shows: one fixed backdrop, so junk RGB under it is never read


def place(h, w, size):
    """(y0, x0, oh, ow): where an h x w image sits on `pix_x`'s size x size
    canvas - enlarged by the largest integer that fits, centred, or NEAREST-
    shrunk to fit when it is bigger than the canvas (16% of held cards)."""
    s = max(h, w)
    k = size // s
    oh, ow = (h * k, w * k) if k else (max(1, h * size // s), max(1, w * size // s))
    return (size - oh) // 2, (size - ow) // 2, oh, ow


def pix_x(path, size):
    """(3, size, size) input: alpha over GREY, enlarged by an integer with
    NEAREST at its own aspect, the rest of the canvas its commonest border
    colour - backdrop, which every label leaves 0. ImageNet's statistics,
    which DINOv3 was trained under."""
    import torch
    from PIL import Image
    im = path.copy() if isinstance(path, Image.Image) else Image.open(path)
    im = im.convert("RGBA")
    a = np.asarray(im).astype(np.float32)
    al = a[..., 3:] / 255
    a = (a[..., :3] * al + GREY * (1 - al)).round().astype(np.uint8)
    y0, x0, oh, ow = place(*a.shape[:2], size)
    a = np.asarray(Image.fromarray(a).resize((ow, oh), Image.NEAREST))
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    cols, n = np.unique(edge, axis=0, return_counts=True)
    out = np.empty((size, size, 3), np.uint8)
    out[:] = cols[n.argmax()]
    out[y0:y0 + oh, x0:x0 + ow] = a
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (torch.from_numpy(out).permute(2, 0, 1).float() / 255 - mean) / std


def pix_label(lab, size, shape=None, mode=None):
    """`lab` (native, or any grid standing for a `shape` image - the teacher's
    square masks) placed where `pix_x` puts its image, 0 elsewhere."""
    from PIL import Image
    y0, x0, oh, ow = place(*(shape or lab.shape), size)
    out = np.zeros((size, size), lab.dtype)
    out[y0:y0 + oh, x0:x0 + ow] = np.asarray(Image.fromarray(lab).resize((ow, oh), mode or Image.NEAREST))
    return out


def model_x(path, size):
    return pix_x(path, size) if PIX else bg.model_x(path, size)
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
# from them are right on 98 of 100 cards. Past the captioners' gate too, so the
# model learns its cuts on the pixel art the corpus keeps: 21,256 of the 135,165
# in the old twentieth were, so the slice is a quarter now, under the same cap
SPR = bank("SELECT f.image_id FROM image_facts f JOIN images i ON i.id = f.image_id"
           " WHERE f.attr = 'bg:subject' AND f.source = 'alpha' AND i.state = 'live'"
           f" AND i.clean_path IS NOT NULL AND {pg.gate_sql()} AND hashint4(i.id::int # 7) % 4 = 0"
           " AND NOT EXISTS (SELECT 1 FROM image_facts c WHERE c.image_id = i.id AND c.attr = 'obj:card')"
           " AND EXISTS (SELECT 1 FROM image_facts m WHERE m.image_id = i.id AND m.attr = 'medium:pixel'"
           "   AND m.conf >= 0.5)", 400 if SMOKE else 60_000)
# gated as the sprites are: 5,484 of the old fiftieth's 19,398, so a tenth now
BACK = bank("SELECT f.image_id FROM image_facts f JOIN images i ON i.id = f.image_id"
            " WHERE f.attr = 'bg:scene' AND f.source = 'head' AND f.conf >= 0.9 AND i.state = 'live'"
            f" AND {pg.gate_sql()} AND hashint4(f.image_id::int # 7) % 10 = 0", 100 if SMOKE else 5_000)
REAL = np.load(CACHE / "ids.npy")
T = np.load(CACHE / "teacher.npy", mmap_mode="r")
N_REAL = 20_000                     # bg_distill's split: the last 300 are held out
real_paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)",
                             ([int(i) for i in REAL],)).fetchall())
print(f"{len(SPR[0]):,} sprite files train / {len(SPR[1]):,} val, {len(BACK[0]):,} / {len(BACK[1]):,}"
      f" scenes, {N_REAL:,} real", flush=True)


def neighbours(ids, k=32):
    """(len(ids), k) row indices of each id's nearest SigLIP2 neighbours among
    `ids`, -1 where an id has no vector. Real overlapping and touching objects
    share a sheet, so they share a style; sprites drawn at random from 60k
    files are a pixel-art knight beside a vector tree, which no real sheet is.
    Cached by the id list, since the matmul and the vector read are minutes."""
    import hashlib
    from pad import dupes
    f = Path(f"scratchpad/obj_style_{hashlib.sha1(np.asarray(ids, np.int64).tobytes()).hexdigest()[:12]}_{k}.npy")
    if f.exists():
        return np.load(f)
    vid, v = dupes.vectors(db, where=f"image_id = ANY('{{{','.join(map(str, ids))}}}'::bigint[])")
    _, cols = dupes.topk_sim(v, np.arange(len(vid)), min(k, len(vid) - 1))
    row = {int(i): r for r, i in enumerate(ids)}
    out = np.full((len(ids), k), -1, np.int64)
    for i, c in zip(vid, cols):
        nb = [row[int(vid[j])] for j in c]
        out[row[int(i)], :len(nb)] = nb
    f.parent.mkdir(exist_ok=True)
    np.save(f, out)
    print(f"style neighbours: {len(vid):,} of {len(ids):,} ids have a vector", flush=True)
    return out


def sprite(path, cap=384):
    """(RGBA cropped to its subject, its pieces) or None. A file over `cap`px is
    a scene or a sheet too big to lay out several of."""
    a = bg.open_rgba(path)
    if max(a.shape[:2]) > cap or min(a.shape[:2]) < 4:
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


# training only, and drawn from `rng` only on that split: the 500 held-out
# composites stay the ones every run was scored on
NB = neighbours([i for i, _ in SPR[0]]) if not SMOKE else None
STYLE = 0.75        # the share of training layouts drawn from one sprite's neighbours
# the share of training layouts that are one big sheet (owner, 2026-10-06): the
# held misses are multi-piece and long cards, and the composites were median
# 127 px against the held files' 90th percentile of 864
SHEET_P = 0.5
SHEET_MAX = 2048


def big_sheet(rng, spr, b, crop=True):
    """(image, labels) of 12-180 placements of 3-12 style-neighbour sprites
    as one wide, tall or big grid - a real sheet repeats a few drawings - or
    None when the bank gave too few. A long one is cut to one of
    `objects.windows`' squares half the time, which is what the window decode
    hands the model. `crop=False` keeps every sheet whole (--cells' val set),
    and a held-out bank draws at random: NB indexes the training bank."""
    j = int(rng.integers(len(spr)))
    pool = [j] + [int(c) for c in NB[j] if c >= 0] if NB is not None and spr is SPR[0] else None
    got, k = [], int(rng.integers(3, 13))
    for t in range(60):
        if len(got) == k:
            break
        own = pool is not None and t < 4 * len(pool)
        s = sprite(spr[pool[rng.integers(len(pool))] if own else rng.integers(len(spr))][1], 96)
        if s is not None and s[1].max() == 1:
            got.append(s[0])
    if len(got) < 3:
        return None
    cell = max(max(a.shape[:2]) for a in got) + 2
    along = max(2, SHEET_MAX // cell)       # cells that fit the long side
    shape = rng.choice(["wide", "tall", "big"])
    if shape == "big":
        cols = int(rng.integers(2, min(along, 14) + 1))
        n = cols * int(rng.integers(2, min(along, 180 // cols) + 1))
    else:
        lines = int(rng.integers(1, 4))
        n = min(180, lines * int(rng.integers(max(2, along // 4), along + 1)))
        cols = -(-n // lines) if shape == "wide" else lines
    im, inst = objects.compose([got[i] for i in rng.integers(len(got), size=n)], rng, b, cols=cols, near=objects.NEAR)
    ws = objects.windows(inst.shape)
    if crop and len(ws) > 1 and rng.random() < 0.5:
        ys, xs = ws[int(rng.integers(len(ws)))]
        im, inst = im.crop((xs.start, ys.start, xs.stop, ys.stop)), objects._renumber(inst[ys, xs])
    return im, inst


def composite(rng, split, b=None):
    """(model input, native instance labels). A quarter are one alpha file
    whole, with its own pieces - real sheets and lineups, real spacing - and
    the rest are 1-9 single-object sprites laid out by `compose`. `b` is a
    backdrop to use instead of a scene, flat or checker one. In training a
    whole file may be a sheet up to 1024px - the sheets past m2f's queries
    were all 9 of its deck's MISSED, and the 384 cap never showed it one - and
    most layouts are one sprite's style neighbours (`neighbours`). Half of
    training draws are a `big_sheet` up to SHEET_MAX instead; the 500 held-out
    composites never are, so their scores stay comparable across runs."""
    spr, back = SPR[split], BACK[split]
    if b is None:
        b = scene(back[rng.integers(len(back))][1]) if rng.random() < 0.4 else None
    while True:
        if split == 0 and rng.random() < SHEET_P:
            got = big_sheet(rng, spr, b)
            if got is None:
                continue
            im, inst = got
        elif rng.random() < 0.25:
            s = sprite(spr[rng.integers(len(spr))][1], 1024 if split == 0 else 384)
            if s is None:
                continue
            im, inst = objects.compose([s[0]], rng, b, parts=[s[1]], near=objects.NEAR * (split == 0))
        else:
            n = int(rng.choice([1, 2, 2, 3, 3, 4, 5, 6, 8, 9]))
            got = []
            pool = None
            if split == 0 and NB is not None and n > 1 and rng.random() < STYLE:
                j = int(rng.integers(len(spr)))
                pool = [j] + [int(c) for c in NB[j] if c >= 0]
            tries = 0
            while len(got) < n:
                # a neighbourhood of sheets has no single sprite to give: then any
                tries += 1
                own = pool is not None and tries <= 4 * len(pool)
                s = sprite(spr[pool[rng.integers(len(pool))] if own else rng.integers(len(spr))][1])
                if s is not None and s[1].max() == 1:      # one object, or it is not one sprite
                    got.append(s[0])
            im, inst = objects.compose(got, rng, b, panel=0.15, near=objects.NEAR * (split == 0))
        if max(inst.shape) <= (SHEET_MAX if split == 0 else 1024) and inst.any():
            return model_x(im, SIZE), inst


val_rng = np.random.default_rng(10**9)
VAL = [composite(val_rng, 1) for _ in range(N_VAL)]
HELD = range(N_REAL, len(REAL)) if not SMOKE else range(N_REAL, N_REAL + 8)

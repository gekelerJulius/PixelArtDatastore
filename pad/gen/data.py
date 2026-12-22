"""The training images: gated live lossless rows the taste model scores >= pref, with a qwen3-vl caption, decoded
whole at their native size onto a key colour and cached as one pickle. Whole, not centre-cropped, so the caption
describes what the model sees; a centre crop of a big scene is a caption of something else."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pad import db, pg

DIR = "scratchpad/iris_caption"
# Sides crop to whole 16 px, so one decode serves every k (one 16 px Iris patch is 16 // k art pixels a side)
CROP = 16
# Key colours an image with transparency is composited onto: the one farthest from its own palette, so the
# background never merges into the sprite. Semi-transparent pixels blend onto it as they would in a scene.
BGS = np.array([[255, 0, 255], [0, 255, 0], [0, 255, 255], [255, 255, 0],
                [255, 0, 0], [0, 0, 255], [128, 0, 255], [255, 128, 0]], np.int16)


def path(min_side, max_side, pref):
    return f"{DIR}/data_{min_side}_{max_side}_{pref:g}.pkl"


def composite(src):
    """-> (native RGB, background colour). SRC is a path or an opened image."""
    from PIL import Image

    from pad import features
    a = np.asarray(features.fit(src if isinstance(src, Image.Image) else Image.open(src)).convert("RGBA")
                   ).astype(np.float32)
    pal = np.unique(a[a[..., 3] > 0][:, :3].astype(np.int16), axis=0)
    d = np.abs(BGS[:, None, :] - pal[None]).max(-1).min(-1) if len(pal) else np.ones(len(BGS))
    bg = BGS[int(d.argmax())].astype(np.float32)
    al = a[..., 3:] / 255
    return np.rint(a[..., :3] * al + bg * (1 - al)).astype(np.uint8), bg.astype(np.uint8)


def rows(min_side, max_side, pref):
    conn = db.connect()
    got = conn.execute(f"""
        SELECT i.id, i.clean_path, c.text FROM images i
        JOIN image_facts f ON f.image_id = i.id AND f.attr = 'pref_pred' AND f.conf >= {pref}
        JOIN captions c ON c.image_id = i.id AND c.model = 'qwen3-vl'
        WHERE i.state = 'live' AND {pg.gate_sql()} AND i.was_lossy = false AND i.clean_path IS NOT NULL
          AND least(i.native_w, i.native_h) >= {min_side} AND greatest(i.native_w, i.native_h) <= {max_side}
        ORDER BY {pg.draw('i.id')}""").fetchall()
    conn.close()
    return [tuple(r) for r in got]


def _prepare(job):
    (i, src, cap), lo, hi = job
    try:
        rgb, _ = composite(src)
    except Exception:  # noqa: BLE001  (an unreadable file is a dropped row; the count says how many)
        return None
    h, w = (s // CROP * CROP for s in rgb.shape[:2])
    if min(h, w) < lo or max(h, w) > hi:  # native_w/h can predate a re-clean
        return None
    y, x = (rgb.shape[0] - h) // 2, (rgb.shape[1] - w) // 2
    return i, rgb[y:y + h, x:x + w], cap


def load(min_side, max_side, pref):
    """-> [(id, (h, w, 3) uint8, caption)] in pg.draw order, decoded once and cached."""
    p = path(min_side, max_side, pref)
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    os.makedirs(DIR, exist_ok=True)
    rs = rows(min_side, max_side, pref)
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        got = [r for r in ex.map(_prepare, ((r, min_side, max_side) for r in rs), chunksize=32) if r is not None]
    print(f"{len(got)} images of {len(rs)} rows in {time.time() - t0:.0f}s", flush=True)
    with open(p, "wb") as f:
        pickle.dump(got, f)
    return got

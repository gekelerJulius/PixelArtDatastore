"""Pixel-rule fixes for bg.detect, prototype (§ 14fg): a palette of up to four
border colours for dither, a peeled frame, and an opening of the border fill so
a 1-px gap in an outline stops the flood. Renders old/new sheets.

    .venv/bin/python probes/bg_proto.py <dir>
"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
sys.path.insert(0, ".")
from pad import db as d, bg
from pad.features import _as_uint32

COVER, MIN_SHARE, MAX_COLS = 0.85, 0.05, 4

def fill(a, depth=0):
    h, w = a.shape[:2]
    if min(h, w) < 6:
        return np.zeros((h, w), bool), []
    u = _as_uint32(a)
    ring = bg._ring(u)
    vals, counts = np.unique(ring, return_counts=True)
    o = counts.argsort()[::-1]
    share = counts[o] / len(ring)
    k = 0
    while k < min(MAX_COLS, len(o)) and share[:k].sum() < COVER and share[k] >= MIN_SHARE:
        k += 1
    if share[:k].sum() < COVER:
        k = 1  # no palette explains the border: the old one-colour rule
        if share[0] < bg.BORDER_FLAT:
            return np.zeros((h, w), bool), []
    match = np.isin(u, vals[o[:k]])
    notes = [f"k{k}"]
    raw = bg._connected(match)
    # a frame: full rings struck, nothing inside - peel it and look again
    t = 0
    while t < min(h, w) // 6 and bg._ring(raw[t:h - t, t:w - t]).mean() > 0.95:
        t += 1
    if t and depth < 3 and raw[t:h - t, t:w - t].mean() < 0.1:
        inner, n2 = fill(a[t:h - t, t:w - t], depth + 1)
        m = raw.copy()
        m[t:h - t, t:w - t] |= inner
        return m, notes + [f"frame{t}"] + n2
    if min(h, w) < 16:
        return raw, notes
    # 1-px channels are gaps in an outline, not canvas: open, keep what touches the border
    # enclosed holes were decided by `_connected`; only the border component is opened
    lab0, _ = ndimage.label(raw)
    outer = np.isin(lab0, np.unique(bg._ring(lab0))) & raw
    seed = ndimage.binary_opening(outer, np.ones((3, 3), bool))
    band = np.zeros_like(raw); band[:2] = band[-2:] = True; band[:, :2] = band[:, -2:] = True
    lab, n = ndimage.label(seed | (outer & band))
    keep = np.zeros(n + 1, bool); keep[np.unique(bg._ring(lab))] = True; keep[0] = False
    return ndimage.binary_dilation(keep[lab], iterations=1, mask=outer) | (raw & ~outer), notes

def sides(m):
    return [m[0].mean(), m[-1].mean(), m[:, 0].mean(), m[:, -1].mean()]

if __name__ == "__main__":
    S = sys.argv[1]
    db = d.connect()
    rows = db.execute("""SELECT DISTINCT ON (a.image_id) a.image_id, a.value, c.value, i.clean_path, i.was_lossy
      FROM answers a JOIN image_facts c ON c.image_id=a.image_id AND c.attr='bg:card'
      JOIN images i ON i.id=a.image_id WHERE a.task='f:bg' ORDER BY a.image_id, a.at DESC""").fetchall()
    tiles = []
    for i, v, c, p, lossy in rows:
        a = bg.open_rgba(p)
        kind, _, m0 = bg.detect(a, bool(lossy))
        m1, notes = (m0, ["alpha"]) if kind == "alpha" else fill(a)
        sd = sides(m1)
        o0 = np.asarray(bg.overlay(a, m0).convert("RGB")); o1 = np.asarray(bg.overlay(a, m1).convert("RGB"))
        W = o0.shape[1] // 2
        im = Image.fromarray(np.concatenate([o0, o1[:, W:]], 1))
        im.thumbnail((780, 260), Image.NEAREST)
        t = Image.new("RGB", (780, 280), (40, 40, 40)); t.paste(im, (0, 20))
        ImageDraw.Draw(t).text((4, 4), f"{i} {v} {kind} old={m0.mean():.2f} new={m1.mean():.2f} {' '.join(notes)} sides(min {min(sd):.2f} max {max(sd):.2f})", fill=(255, 255, 0))
        tiles.append((v, t))
        print(i, v, kind, f"{m0.mean():.2f} {m1.mean():.2f}", notes, [round(x, 2) for x in sd])
    tiles.sort(key=lambda x: x[0] != "wrong")
    for s in range(0, len(tiles), 8):
        sh = Image.new("RGB", (780, 1120 * 2 // 1))
        for k, (_, t) in enumerate(tiles[s:s + 8]):
            sh.paste(t, (0, k * 280))
        sh.save(f"{S}/new{s // 8}.png")

"""Tie related images together: animation frames, sprite sheets, and variants
of the same subject (a character drawn facing four directions, say).

Three different mechanisms, because they are three different relationships:
frames come from the file container, sheet cells from image geometry, and
variants from embedding similarity below the duplicate threshold.
"""
import numpy as np
from PIL import Image, ImageSequence

MIN_CELLS = 4          # fewer than this is not a sheet, it is a picture
SIZE_JITTER = 1        # allowed pixel variation in cell size


def frames(path):
    """Animation frames, or a single frame for a still image."""
    with Image.open(path) as im:
        return [f.convert("RGBA").copy() for f in ImageSequence.Iterator(im)]


def _bands(mask):
    """Runs of False (content) separated by runs of True (background lines)."""
    out, start = [], None
    for i, is_bg in enumerate(mask):
        if not is_bg and start is None:
            start = i
        elif is_bg and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _cells_only(bands, jitter=SIZE_JITTER):
    """Keep the bands whose size matches the dominant one.

    Sheets are commonly annotated — a caption strip under every sprite shows up
    as bands of its own — so demanding that *every* band be uniform finds no
    grid at all. The modal size is the cell; everything else is furniture.
    """
    sizes = np.array([e - s for s, e in bands])
    if not len(sizes):
        return []
    cell = max(sizes, key=lambda x: np.sum(np.abs(sizes - x) <= jitter))
    return [b for b, sz in zip(bands, sizes) if abs(sz - cell) <= jitter]


def detect_sheet(a, min_cells=MIN_CELLS):
    """Find a grid of sprites separated by uniform gutters.

    Returns (row_bands, col_bands) or None. Sheets whose frames are packed edge
    to edge have no gutters to find; those need content segmentation.
    ponytail: gutter-based only, add connected-component splitting if packed
    sheets turn up often in scraped data.
    """
    # packed uint32, not np.unique(..., axis=0): the structured-row sort is ~10x
    # slower and this runs over every image in the corpus. Same helper the ingest
    # and clean paths already use.
    from .features import _as_uint32

    packed = _as_uint32(a.reshape(-1, a.shape[-1]))
    colors, counts = np.unique(packed, return_counts=True)
    is_bg = (packed == colors[counts.argmax()]).reshape(a.shape[:2])

    rows = _cells_only(_bands(is_bg.all(axis=1)))
    cols = _cells_only(_bands(is_bg.all(axis=0)))
    if len(rows) * len(cols) < min_cells or (len(rows) < 2 and len(cols) < 2):
        return None
    return rows, cols


def _components(pairs):
    """{root: [ids]} for every connected group of more than one id.

    scipy (already a dependency, via clean.py) does the union-find in C; the
    only work here is mapping arbitrary image ids onto 0..n-1 and back.
    """
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    ids = sorted({x for p in pairs for x in p})
    if not ids:
        return {}
    at = {v: i for i, v in enumerate(ids)}
    r = [at[a] for a, b in pairs]
    c = [at[b] for a, b in pairs]
    n = len(ids)
    g = coo_array((np.ones(len(r), np.int8), (r, c)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    out = {}
    for i, lab in enumerate(label):
        out.setdefault(int(lab), []).append(ids[i])
    return {min(v): sorted(v) for v in out.values() if len(v) > 1}


def cluster_variants(db, lo=0.80, hi=0.97, table="emb_image"):
    """Group images similar enough to be related but not similar enough to be
    duplicates — the same character from another angle, another frame, or in
    another palette."""
    from . import dupes

    return _components([(a, b) for a, b, s in dupes.semantic(db, table, threshold=lo)
                        if s < hi])


def record(db, clusters, kind):
    """Write clusters to the groups table and stamp members with the group id."""
    n = 0
    for members in clusters.values():
        cur = db.execute("INSERT INTO groups (kind, size) VALUES (?, ?)",
                         (kind, len(members)))
        db.executemany("UPDATE images SET group_id=? WHERE id=?",
                       [(cur.lastrowid, m) for m in members])
        n += 1
    db.commit()
    return n


def demo():
    """A gutter grid is found, and the packed-uint32 background matches the
    structured-row np.unique it replaced."""
    a = np.zeros((64, 64, 4), np.uint8)
    a[..., 3] = 255
    for r in range(4):          # 8x8 sprites on a 16px pitch: background is the mode
        for c in range(4):
            a[r * 16 + 4:r * 16 + 12, c * 16 + 4:c * 16 + 12] = [200, 30, 30, 255]

    from .features import _as_uint32
    flat = a.reshape(-1, 4)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    packed, pcounts = np.unique(_as_uint32(flat), return_counts=True)
    assert ((a == colors[counts.argmax()]).all(-1)
            == (_as_uint32(flat) == packed[pcounts.argmax()]).reshape(64, 64)).all()

    rows, cols = detect_sheet(a)
    assert len(rows) == len(cols) == 4, (rows, cols)
    assert all(e - s == 8 for s, e in rows + cols), (rows, cols)
    assert detect_sheet(np.dstack([np.zeros((32, 32, 3), np.uint8),
                                   np.full((32, 32), 255, np.uint8)])) is None

    assert _components([(1, 2), (2, 3), (7, 9)]) == {1: [1, 2, 3], 7: [7, 9]}
    print(f"ok: 4x4 sheet of 8px cells, background mask matches np.unique(axis=0)")


if __name__ == "__main__":
    demo()

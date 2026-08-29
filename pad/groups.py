"""Tie related images together: animation frames, sprite sheets, and variants
of the same subject (a character drawn facing four directions, say).

Three different mechanisms, because they are three different relationships:
frames come from the file container, sheet cells from image geometry, and
variants from embedding similarity below the duplicate threshold.
"""
import hashlib
import json
import os
import sqlite3

import numpy as np
from PIL import Image, ImageSequence

from . import db as _db

MIN_CELLS = 4          # fewer than this is not a sheet, it is a picture
SIZE_JITTER = 1        # allowed pixel variation in cell size
MIN_KEPT = 0.6         # share of bands that must be cells, not furniture
MAX_CELLS = 400        # above this it is a texture or a pattern, not an asset sheet.
                       # Not lower, however tempting: an LPC character sheet is
                       # 13x21 = 273 frames, and 150 threw the whole LPC corpus
                       # out to win a handful of dungeon-map screenshots
MIN_CELL_PX = 8        # below this a 'cell' is a detail, not a sprite
MIN_SHEET_PX = 32      # a sheet has to be bigger than one sprite
MAX_CELL_ASPECT = 4    # a cell is a sprite, not a strip: 8x240 is a cut picture
MAX_COV_SPREAD = 0.10  # spread of per-cell ink coverage; see _uniform_cells
MIN_STRONG_CELLS = 12  # a grid this big, in both axes, is evidence by itself
SHEETNESS_MIN = 0.02   # ...anything smaller has to look like a sheet too
SUSPECT = -1           # images.sheet: a grid was found, but not trusted enough
                       # to cut. Kept as a label rather than thrown away, so a
                       # model trained on the corpus can learn "probably a sheet"
MIN_SPAN = 0.05        # the grid has to be most of the picture, not a corner of
                       # it: two bands off a dashed border "found" a 2x2 grid in
                       # an 8x8 patch of a deer skull and cut the drawing up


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


def _tile(kept, n):
    """Turn the bands that were found into the regular grid they imply.

    Bands are what the background mask happened to reveal, and it hides cells
    constantly: two frames whose sprites touch read as one band, an empty frame
    leaves none at all. But a sheet has one pitch, so once the kept bands agree
    on a step the rest of the axis follows from it — including the cells that
    were never visible. An axis whose bands disagree on the step is not a grid
    (four trees in a picture are also four similar-sized blobs), and returns
    None so the image is left whole.
    """
    starts = np.array([s for s, _ in kept])
    cell = kept[0][1] - kept[0][0]
    if len(kept) < 3:
        # too few to have a pitch to disagree with — but the bands are the ink,
        # not the cells, so handing them back crops every sprite to its own
        # bounding box. If they tile the axis, cut on that instead.
        # the step between two bands may itself span an empty cell, so try it
        # halved and thirded too, coarsest first
        base = starts[1] - starts[0] if len(kept) == 2 else n
        for cand in (base / k for k in range(1, 5)):
            p = _snap(cand, n, kept)
            if p:
                return [(s, s + p) for s in range(0, n, p)]
        return kept
    # the smallest step, not the median: a sheet with a whole empty row in it
    # shows a gap of two or three pitches there, and every gap has to come out
    # a whole number of pitches for the axis to be a grid at all
    d = np.diff(starts)
    pitch = int(d.min())
    k = np.round(d / pitch)
    if pitch < cell or k.max() > 4 \
            or not (np.abs(d - k * pitch) <= max(2, 0.1 * pitch)).all():
        return None
    # the min diff is one noisy sample of the pitch — ink bands wobble a pixel
    # or two either side — and using it walks the grid steadily off true: an
    # LPC sheet read 62 for a real 64 and every row after the third straddled
    # two sprites. Refit over the whole span instead, where the error divides.
    pitch = (starts[-1] - starts[0]) / k.sum()
    p = _snap(pitch, n, kept)
    if p:                             # cells tile the canvas: cut on the frame
        return [(s, s + p) for s in range(0, n, p)]
    pitch = int(round(pitch))
    # cut on the frame, not on the ink: half the gutter goes to each side, so a
    # sprite that is a little bigger than the modal one keeps its edges and
    # still cannot bleed into its neighbour
    gap = (pitch - cell) // 2
    first = starts[0] % pitch
    return [(max(0, s - gap), min(n, s + cell + gap))
            for s in range(first, n - cell + 1, pitch)]


def _snap(pitch, n, kept):
    """The exact cell pitch, if the cells tile the axis with no margin.

    Sheets are authored on a round cell size and exported edge to edge, so the
    true pitch nearly always divides the axis length exactly. Snapping to that
    divisor turns an estimate off by a pixel into the real grid — but only if
    every band the mask found still sits inside a single cell, which is what
    rules out the sheets that really do have an outer margin.
    """
    lo, hi = int(pitch * 0.9), int(pitch * 1.1) + 1
    for p in sorted((p for p in range(max(1, lo), hi) if n % p == 0),
                    key=lambda p: abs(p - pitch)):
        if all(s // p == (e - 1) // p for s, e in kept):
            return p
    return None


def _axis(mask):
    """The cell bands along one axis, or None if this axis is not a grid."""
    bands = _bands(mask)
    kept = _cells_only(bands)
    if not kept or len(kept) < MIN_KEPT * len(bands):
        return None
    return _tile(kept, len(mask))


def _bg_mask(a):
    """Where the background is: transparent pixels if the image really uses
    alpha, otherwise the modal colour.

    Alpha first, not the plain mode: on a sheet whose sprites cover most of the
    canvas the mode is a sprite colour, and every gutter disappears with it.
    """
    from .features import _as_uint32

    if (a[..., 3] == 0).mean() > 0.02:
        return a[..., 3] == 0
    # packed uint32, not np.unique(..., axis=0): the structured-row sort is ~10x
    # slower and this runs over every image in the corpus. Same helper the ingest
    # and clean paths already use.
    packed = _as_uint32(a.reshape(-1, a.shape[-1]))
    colors, counts = np.unique(packed, return_counts=True)
    return (packed == colors[counts.argmax()]).reshape(a.shape[:2])


def _grid(a, is_bg, min_cells=MIN_CELLS):
    """The gutter geometry alone: rows and columns of cells, or None.

    Says only "the background forms a regular lattice here". Whether what sits
    between the gutters is a sheet is _plausible's question — an artwork can
    have gutters by accident, and often does.
    """
    if min(a.shape[:2]) < MIN_SHEET_PX:
        return None
    rows, cols = _axis(is_bg.all(axis=1)), _axis(is_bg.all(axis=0))
    if not (rows and cols) or len(rows) * len(cols) < min_cells \
            or (len(rows) < 2 and len(cols) < 2) \
            or len(rows) * len(cols) > MAX_CELLS:
        return None
    return rows, cols


def _weak(grid):
    """Is this lattice thin evidence on its own?

    A 13x21 grid of even gutters is not something a drawing does by accident. A
    1xN strip or a 2x2 is: every wrong split left after the geometry tests is
    one of those shapes.
    """
    rows, cols = grid
    return min(len(rows), len(cols)) == 1 \
        or len(rows) * len(cols) < MIN_STRONG_CELLS


def _plausible(a, is_bg, grid):
    """Is this lattice a sheet of sprites, or a picture that happens to have
    background lines running through it?

    Hand-checking 60 splits found 10 wrong ones — nameplate banners, a font
    specimen, dungeon-map screenshots, a portrait against a flat sky, an
    illustration with a dashed border. Three cheap tests reject 8 of them and
    cost 1 of the 50 correct splits, which is the trade this module already made
    once: a missed sheet is recoverable, an artwork cut into strips is 30 pieces
    of garbage in the corpus forever. The two that still get through are
    screenshots of tile-based game maps, where the grid is real and the cells
    genuinely are tiles — the wrongness is that the picture is a screenshot,
    which is `notpix`'s job downstream, not this detector's.
    """
    rows, cols = grid
    ch, cw = rows[0][1] - rows[0][0], cols[0][1] - cols[0][0]
    # a cell is a sprite, not a strip: the 8x240 two-colour "sprites" that
    # started this all came out of a gradient cut into columns
    if max(ch, cw) > MAX_CELL_ASPECT * min(ch, cw) or min(ch, cw) < MIN_CELL_PX:
        return False
    # the grid has to be most of the picture, not a corner of it: two bands off
    # a dashed border found a 2x2 grid inside an 8x8 patch of a deer skull
    if (sum(e - s for s, e in rows) * sum(e - s for s, e in cols)
            < MIN_SPAN * a.shape[0] * a.shape[1]):
        return False
    return _uniform_cells(~is_bg, rows, cols)


def detect_sheet(a, min_cells=MIN_CELLS):
    """Find a grid of sprites separated by uniform gutters.

    Returns (row_bands, col_bands) or None. Sheets whose frames are packed edge
    to edge have no gutters to find. A seam detector for those was tried and
    removed: tile boundaries look like any other high-frequency detail, so on
    300 reddit images it flagged 16 ordinary artworks (a potted plant, a
    spaceship) as tilesets to win 10 real sheets on opengameart, where the
    gutter path already found 99. A wrongly split artwork is worse than a
    missed sheet, and the packed sheets are the minority case.
    ponytail: gutter-based only; if packed sheets ever matter, segment on
    content instead of on seams.
    """
    is_bg = _bg_mask(a)
    grid = _grid(a, is_bg, min_cells)
    return grid if grid and _plausible(a, is_bg, grid) else None


def _uniform_cells(ink, rows, cols, tol=MAX_COV_SPREAD):
    """Do the drawn cells hold comparable amounts of ink?

    The gutter test says nothing about what sits between the gutters, and that
    is where it went wrong: a nameplate banner, a font specimen and a portrait
    against flat sky all have rows and columns of pure background in the right
    places. What they do not have is a *repeated* payload — cut them up and the
    cells run from empty to solid, while a sheet draws one sprite of one rough
    size in every frame.

    Empty cells are excluded before the spread is measured, not counted against
    it: a tileset is mostly empty frames by nature, and split() drops those
    anyway. It is the *drawn* cells that have to agree.
    """
    h = min(e - s for s, e in rows)
    w = min(e - s for s, e in cols)
    cov = np.array([ink[y:y + h, x:x + w].mean() for y, _ in rows for x, _ in cols])
    drawn = cov[cov > 0.005]
    return len(drawn) < 2 or drawn.std() <= tol


# Zero-shot phrases scored against the image's own SigLIP2 vector, the same
# trick (and the same vectors) notpix.py uses. Geometry cannot tell a nameplate
# banner or a stack of comic panels from a row of animation frames — they are
# the same lattice — but the embedding can, because the difference is what the
# picture *is*.
SHEET_PHRASES = [
    "a sprite sheet", "a grid of pixel art sprites", "a pixel art tile set",
    "pixel art characters in a grid", "a sheet of pixel art game icons",
    "the same character drawn in several poses",
]
NOT_SHEET_PHRASES = [
    "a name plate with a word written on it", "pixel art text lettering",
    "a banner with text on it", "a screenshot of a game map",
    "a pixel art landscape scene", "a poster with big numbers on it",
]
PROMPTS = _db.STORE / "sheet_prompts.npz"


def _prompt_vectors():
    """The phrase vectors, computed once ever and cached in the store.

    Loading SigLIP2's text tower costs seconds and a GPU; twelve fixed strings
    do not change, so the split stage reads a 40 KB file instead and stays the
    cheap CPU stage it has always been.
    """
    if not PROMPTS.exists():
        from . import embed
        np.savez(PROMPTS, pos=embed.query_text(SHEET_PHRASES),
                 neg=embed.query_text(NOT_SHEET_PHRASES))
    d = np.load(PROMPTS)
    return d["pos"], d["neg"]


def sheetness(db, id_):
    """How much this image looks like a sheet, or None if it has no vector yet.

    Positive means "more sheet than banner/scene/screenshot". Calibrated on 118
    hand-checked images: real sheets sit around 0.04, the wrong splits below
    0.02.
    """
    try:
        row = db.execute("SELECT embedding FROM emb_image WHERE image_id=?",
                         (id_,)).fetchone()
    except sqlite3.OperationalError:
        return None            # a store where nothing has been embedded yet
    if row is None:
        return None
    v = np.frombuffer(row[0], np.float32)
    pos, neg = _prompt_vectors()
    return float((v @ pos.T).max() - (v @ neg.T).max())


SHEETS = str(_db.STORE / "sheets")   # absolute: `db` is shadowed by the arg below


def split(db, row, a, grid, root=SHEETS):
    """Cut a detected sheet into its cells and ingest each as its own image.

    The cells become ordinary images rows — they clean, embed and caption like
    anything else — tied together by a `sheet` group and carrying the parent's
    metadata, because the artist's title describes all of them and the merge in
    attrs.py trusts it above every model.

    Blank and repeated cells are dropped before they are written: a tileset is
    mostly empty frames and copies of the same tile, and ingest would only
    reject them one file later as "blank".
    """
    from . import ingest
    from .features import _as_uint32

    os.makedirs(root, exist_ok=True)
    meta = json.loads(row["meta"] or "{}")
    # re-splitting the same sheet must land in the same group with the same
    # cells, so `pad split --redo` after a detector change is safe to run
    old = db.execute("SELECT group_id g FROM images WHERE id=? AND sheet>0",
                     (row["id"],)).fetchone()
    gid = (old and old["g"]) or db.execute(
        "INSERT INTO groups (kind, size) VALUES ('sheet', 0)").lastrowid
    ids, seen = [], set()
    for r, (y0, y1) in enumerate(grid[0]):
        for c, (x0, x1) in enumerate(grid[1]):
            cell = np.ascontiguousarray(a[y0:y1, x0:x1])
            if len(np.unique(_as_uint32(cell.reshape(-1, 4)))) <= 1:
                continue                        # empty frame
            key = hashlib.sha256(cell.tobytes()).digest()
            if key in seen:
                continue                        # the same tile again
            seen.add(key)
            p = os.path.join(root, f"{row['id']}_{r}_{c}.png")
            Image.fromarray(cell).save(p)
            id_ = ingest.add(db, p, row["source"], row["license"],
                             json.dumps(meta | {"sheet_of": row["id"], "cell": [r, c]}))
            if id_ is None:   # already ingested on an earlier split of this sheet
                known = db.execute("SELECT id FROM images WHERE path=?", (p,)).fetchone()
                id_ = known and known["id"]
            if id_:
                ids.append(id_)
    if not ids:
        db.execute("DELETE FROM groups WHERE id=?", (gid,))
        gid = None
    else:
        db.execute("UPDATE groups SET size=? WHERE id=?", (len(ids), gid))
    # sheet=0 on the cells: they are cut already, and a cell must never be
    # re-examined as a sheet of its own.
    db.executemany("UPDATE images SET group_id=?, sheet=0 WHERE id=?",
                   [(gid, i) for i in ids])
    db.execute("UPDATE images SET sheet=?, group_id=COALESCE(?, group_id) WHERE id=?",
               (len(ids), gid, row["id"]))
    db.commit()
    return ids


def unsplit(db, id_):
    """Retire the cells cut from an image that is no longer judged a sheet.

    The detector gets tighter over time and `pad split --redo` re-examines
    everything; without this the cells of a since-rejected sheet stay in the
    corpus forever, which is exactly the garbage the tightening was for. They
    go through ingest.retire, so the files stay on disk and `pad restore` can
    bring them back if the judgement was wrong.
    """
    from . import ingest

    # `meta->>sheet_of`, not the group: a sheet group is *supposed* to hold one
    # sheet's cells, and one in the live store held 28k cells off 245 different
    # sheets, so retiring by group id took 245 innocent sheets apart. The
    # parentage in meta is written per cell and cannot drift like that.
    # idx_sheet_of makes the lookup an index seek instead of a table scan.
    cells = db.execute("SELECT * FROM images"
                       " WHERE json_extract(meta,'$.sheet_of')=?", (id_,)).fetchall()
    if not cells:
        return 0
    for c in cells:
        ingest.retire(db, c, "unsplit: parent is not a sheet")
    db.execute("DELETE FROM groups WHERE id IN"
               " (SELECT group_id FROM images WHERE id=? AND group_id IS NOT NULL)", (id_,))
    db.execute("UPDATE images SET group_id=NULL WHERE id=?", (id_,))
    db.commit()
    return len(cells)


def run(db, limit=None, where="1", redo=False):
    """Find and split every sheet not looked at yet. Yields (id, cells cut).

    Resumable on images.sheet: NULL is unexamined, 0 is "not a sheet" (or is a
    cell of one), -1 is "a grid was found but not trusted" — a suspected sheet,
    left whole and labelled as such for whatever is trained on this corpus —
    and n is the number of cells this image was cut into. The sheet itself
    stays in the corpus — "sixteen character portraits in a grid" is a true
    caption for it — with `sheet` marking what it is.
    """
    from . import ingest

    # `redo` re-examines what a previous detector already judged, rather than
    # clearing `sheet` and letting the normal query find it: the two are the
    # same set of rows either way, but leaving the flag alone keeps the rows
    # invisible to a pipeline splitting concurrently, which is otherwise a
    # second writer working the same queue. Cells are excluded by parentage —
    # they carry sheet=0 and must never be re-examined as sheets of their own.
    todo = ("sheet IS NOT NULL AND json_extract(meta,'$.sheet_of') IS NULL"
            if redo else "sheet IS NULL")
    rows = db.execute(
        "SELECT id, path, clean_path, source, license, meta FROM images"
        f" WHERE {todo} AND clean_path IS NOT NULL AND ({where})"
        + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    for row in rows:
        try:
            a = np.asarray(Image.open(row["clean_path"]).convert("RGBA"))
        except Exception as e:
            ingest.unusable(db, row["id"], f"cannot decode: {e}")
            continue
        is_bg = _bg_mask(a)
        grid = _grid(a, is_bg)
        ok = bool(grid) and _plausible(a, is_bg, grid)
        if ok and _weak(grid):
            # a small or one-dimensional lattice is the shape a banner, a comic
            # strip and a poster collage all make. Geometry cannot rule those
            # out — ask the embedding what the picture is. No vector (nothing
            # embedded yet, or `pad split` run on its own): geometry stands,
            # rather than the row waiting on a stage that may never fill it in.
            score = sheetness(db, row["id"])
            ok = score is None or score >= SHEETNESS_MIN
        if not ok:
            # a re-examined image may have been split under looser rules
            unsplit(db, row["id"])
            db.execute("UPDATE images SET sheet=? WHERE id=?",
                       (SUSPECT if grid else 0, row["id"]))
            db.commit()
            yield row["id"], SUSPECT if grid else 0
            continue
        # a re-examined sheet may cut on a different grid than last time, and
        # the cells of the old one are named for their old row and column, so
        # split() would leave them in the corpus beside the new ones forever.
        # No-op (one index seek) for a sheet that was never cut.
        unsplit(db, row["id"])
        yield row["id"], len(split(db, row, a, grid))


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
    """A gutter grid is found, the pitch survives a missing and a merged cell,
    a picture of unevenly spaced blobs is not a sheet, and a split round-trips
    through the db into one group of cells.
    """
    import tempfile

    def sheet(rows, cols, cell=8, pitch=16, skip=()):
        a = np.zeros((rows * pitch, cols * pitch, 4), np.uint8)
        a[..., 3] = 255
        for r in range(rows):
            for c in range(cols):
                if (r, c) in skip:
                    continue
                y, x = r * pitch + 4, c * pitch + 4
                a[y:y + cell, x:x + cell] = [200, 30, 30, 255]
                a[y, x] = [10, 20 * r + 5 * c, 90, 255]   # two-tone and unique:
                # a one-colour cell is "blank" to features.reject, and two
                # identical cells are deduped away before they are written
        return a

    from .features import _as_uint32
    flat = sheet(4, 4).reshape(-1, 4)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    packed, pcounts = np.unique(_as_uint32(flat), return_counts=True)
    assert ((sheet(4, 4) == colors[counts.argmax()]).all(-1)
            == (_as_uint32(flat) == packed[pcounts.argmax()]).reshape(64, 64)).all()

    rows, cols = detect_sheet(sheet(4, 4))
    assert len(rows) == len(cols) == 4, (rows, cols)
    # 8px of ink on a 16px pitch: the cut is the whole frame, gutter included
    assert all(e - s == 16 for s, e in rows + cols), (rows, cols)
    assert [s for s, _ in rows] == [e for e, _ in zip([0, 16, 32, 48], rows)], rows
    # an empty frame and a whole empty row leave no band behind; the pitch that
    # the other cells agree on has to put them back
    rows, cols = detect_sheet(sheet(4, 4, skip=[(1, 1)] + [(2, c) for c in range(4)]))
    assert len(rows) == len(cols) == 4, (rows, cols)

    assert detect_sheet(np.dstack([np.zeros((32, 32, 3), np.uint8),
                                   np.full((32, 32), 255, np.uint8)])) is None
    assert detect_sheet(sheet(2, 2, cell=2, pitch=8)) is None, "cells below MIN_CELL_PX"
    # the three ways a picture used to pass for a sheet
    strip = np.zeros((64, 256, 4), np.uint8)          # 8px columns of one colour:
    strip[..., 3] = 255                               # cells would be 8x64 strips
    strip[:, ::16] = [7, 7, 7, 255]
    assert detect_sheet(strip) is None, "a cut-up gradient is not a sheet"
    uneven = sheet(4, 4)                    # half the frames drawn full, half of
    for r in range(2):                      # them a speck in the corner: the
        for c in range(4):                  # shape a banner, a font sheet or a
            y, x = r * 16 + 4, c * 16 + 4   # portrait leaves behind
            uneven[y:y + 8, x:x + 8] = [0, 0, 0, 255]
            uneven[y:y + 2, x:x + 8] = [10, 20 * r + 5 * c, 90, 255]
    assert detect_sheet(uneven) is None, "cells must carry comparable ink"
    corner = np.zeros((256, 256, 4), np.uint8)        # a 2x2 grid of specks in
    corner[..., 3] = 255                              # one corner of a drawing
    for y in (4, 12):
        for x in (4, 12):
            corner[y:y + 8, x:x + 8] = [1, 2, y + x, 255]
    assert detect_sheet(corner) is None, "a grid must span the picture"
    # thin evidence is exactly the 1xN and 2x2 shapes, and only those, get the
    # embedding asked about them
    assert _weak(([(0, 8)], [(0, 8)] * 9)) and _weak(([(0, 8)] * 2, [(0, 8)] * 2))
    assert not _weak(([(0, 8)] * 4, [(0, 8)] * 4))
    # four blobs of the same size at four different spacings: a picture, not a grid
    scene = np.zeros((80, 80, 4), np.uint8)
    scene[..., 3] = 255
    for y in (2, 20, 50, 74):
        scene[y:y + 4, 10:14] = [9, 9, 9, 255]
    assert detect_sheet(scene) is None, "irregular pitch must not read as a sheet"

    with tempfile.TemporaryDirectory() as tmp:
        d = _db.connect(":memory:")
        a = sheet(2, 2, skip=[(1, 1)])
        p = os.path.join(tmp, "s.png")
        Image.fromarray(a).save(p)
        from . import ingest
        pid = ingest.add(d, p, "test")
        d.execute("UPDATE images SET clean_path=path WHERE id=?", (pid,))
        row = d.execute("SELECT * FROM images WHERE id=?", (pid,)).fetchone()
        ids = split(d, row, a, detect_sheet(a), root=tmp)
        # three drawn cells, each a different colour, and the empty one dropped
        assert len(ids) == 3, ids
        gid = d.execute("SELECT group_id FROM images WHERE id=?", (pid,)).fetchone()[0]
        assert [r[0] for r in d.execute("SELECT group_id FROM images WHERE id IN"
                                        f" ({','.join('?' * 3)})", ids)] == [gid] * 3
        assert d.execute("SELECT kind, size FROM groups WHERE id=?",
                         (gid,)).fetchone()[:] == ("sheet", 3)
        assert split(d, row, a, detect_sheet(a), root=tmp) == ids, "redo is idempotent"
        cell = d.execute("SELECT meta FROM images WHERE id=?", (ids[0],)).fetchone()[0]
        assert json.loads(cell)["sheet_of"] == pid

        # a tightened detector must take its old cells back out of the corpus
        assert unsplit(d, pid) == 3
        assert d.execute("SELECT count(*) FROM images WHERE group_id=?",
                         (gid,)).fetchone()[0] == 0
        assert d.execute("SELECT count(*) FROM groups WHERE id=?", (gid,)).fetchone()[0] == 0
        assert d.execute("SELECT count(*) FROM rejects").fetchone()[0] == 3
        assert unsplit(d, pid) == 0, "nothing left to unsplit"

        # ...and a 2x2 that the embedding says is a banner is not cut at all
        if PROMPTS.exists():
            pos, _ = _prompt_vectors()
            _db.vec_table(d, "emb_image", pos.shape[1])
            d.execute("INSERT INTO emb_image (image_id, embedding) VALUES (?, ?)",
                      (pid, (-pos[0]).astype(np.float32).tobytes()))   # as unlike a
            d.execute("UPDATE images SET sheet=NULL WHERE id=?", (pid,))  # sheet as
            assert list(run(d, where=f"id={pid}")) == [(pid, SUSPECT)]    # it gets
            assert d.execute("SELECT count(*) FROM images WHERE"
                             " json_extract(meta,'$.sheet_of')=?", (pid,)).fetchone()[0] == 0

    print("ok: 4x4 grid with holes recovered, strip/uneven/corner rejected,"
          " 3 cells split into 1 group, unsplit again, and a 2x2 the embedding"
          " calls a banner left whole")


if __name__ == "__main__":
    demo()

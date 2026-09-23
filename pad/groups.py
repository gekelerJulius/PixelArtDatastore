"""Tie related images together: animation frames, sprite sheets, and variants
of the same subject (a character drawn facing four directions, say).

Three different mechanisms, because they are three different relationships:
frames come from the file container, sheet cells from image geometry, and
variants from embedding similarity below the duplicate threshold.
"""
import json
import sqlite3

import numpy as np
from PIL import Image, ImageDraw

from . import db as _db
from . import dupes

MIN_CELLS = 4          # fewer than this is not a sheet, it is a picture
SIZE_JITTER = 1        # allowed pixel variation in cell size
MIN_KEPT = 0.6         # share of bands that must be cells, not furniture
MAX_CELLS = 400        # above this it is a texture or a pattern, not an asset sheet.
                       # Not lower, however tempting: an LPC character sheet is
                       # 13x21 = 273 frames, and 150 threw the whole LPC corpus
                       # out to win a handful of dungeon-map screenshots
MIN_CELL_PX = 16       # below this a 'cell' is a detail, not a sprite; also
                       # features.MIN_SIDE, which would reject every cut cell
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


def frames(path):
    """The frames inside an animated container (GIF, APNG, animated WebP).

    One element for a still image, so `len(frames(p)) > 1` is the whole test for
    "this file is an animation". Counted, never decoded into memory: a long GIF
    is thousands of full-size frames and the caller only wants how many.
    """
    try:
        with Image.open(path) as im:
            return list(range(getattr(im, "n_frames", 1)))
    except Exception:
        return [0]     # unreadable here is not this stage's problem to report


# `count_frames` and FRAMES_PENDING were here: the `frames` stage. It is one
# getattr inside `features.extract` now (redesign § 8) - +0.49ms on a GIF and
# nothing measurable on PNG or WebP, 0.027ms an image corpus-wide, against a
# stage whose ordering SELECT alone was ~6.5s a call. `frames()` above stays:
# `split` still asks how many frames one file has.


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


# Sources whose every image is the same grid by construction. The gutter
# detector is not wrong on these, it is *inapplicable*: `hf:lpc-4view` is 128x128
# character turnarounds with the four views packed edge to edge, and a packed
# sheet has no gutters to find (see detect_sheet). It found 1,731 of them and
# missed 48,038 - 3.4% consistency on a source uniform to the pixel, where 300
# sampled rows are all 128x128 with ink in every quadrant (min 0.18 coverage).
# One dict entry is exact; loosening the detector to catch these would risk
# every other source, which is the trade detect_sheet already refused.
SOURCE_GRIDS = {"hf:lpc-4view": (2, 2)}


def fixed_grid(a, rows, cols):
    """The (row_bands, col_bands) `split` wants, for a known even lattice."""
    h, w = a.shape[:2]
    return ([(r * h // rows, (r + 1) * h // rows) for r in range(rows)],
            [(c * w // cols, (c + 1) * w // cols) for c in range(cols)])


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
        row = db.execute("SELECT v FROM emb_image WHERE image_id=?",
                         (id_,)).fetchone()
    except sqlite3.OperationalError:
        return None            # a store where nothing has been embedded yet
    if row is None:
        return None
    v = row[0].to_numpy().astype(np.float32)
    pos, neg = _prompt_vectors()
    return float((v @ pos.T).max() - (v @ neg.T).max())


def record_grid(db, id_, grid):
    """Write what the detector found: `images.sheet` = cells, and the geometry
    in `image_side.meta.grid` so anything downstream can cut on demand.

    The cut itself is gone (entry 74). It cost 25 days of pending and 1.43M cell
    rows, and every one of those was a fragment of an image the corpus already
    held: a sheet's parts are grouped by being one file, and a generative model
    can only learn the sheet as a form if the sheet is what it is shown.
    """
    (r0, r1), (c0, c1) = grid[0][0], grid[1][0]
    n = len(grid[0]) * len(grid[1])
    db.execute(
        "INSERT INTO image_side (image_id, meta) VALUES (?, ?)"
        " ON CONFLICT (image_id) DO UPDATE"
        " SET meta = coalesce(image_side.meta, '{}'::jsonb) || EXCLUDED.meta",
        (id_, json.dumps({"grid": {"rows": len(grid[0]), "cols": len(grid[1]),
                                   "cw": c1 - c0, "ch": r1 - r0}})))
    db.execute("UPDATE images SET sheet=?, has_meta=true WHERE id=?", (n, id_))
    db.commit()
    return n


UNCUT = "unsplit: parent is not a sheet"


def uncut(db, batch=20_000):
    """Retire every cell the cutting era left behind. Yields the running total.

    One UPDATE per batch, not `ingest.retire` per row: the reason string and
    the state are the only things that change, and 1.43M single-row commits is
    a day of fsyncs. The reason is the one `purge.DETERMINISTIC` already knows
    and `pad restore --reason 'unsplit%'` already inverts, so nothing about
    this pass is new except its size.

    Parentage from `meta`, never from the `sheet` group: one live sheet group
    held 28k cells off 245 different sheets (see the deleted `unsplit`), and
    `idx_side_meta` makes the membership test an index lookup.
    """
    from .ingest import _now

    done = 0
    while True:
        n = db.execute(
            "UPDATE images SET state='rejected', reason=?, retired_at=?"
            " WHERE id IN (SELECT i.id FROM images i"
            "   JOIN image_side s ON s.image_id = i.id"
            "   WHERE jsonb_exists(s.meta, 'sheet_of') AND i.state = 'live'"
            f"  LIMIT {int(batch)})", (UNCUT, _now())).rowcount
        db.commit()
        if not n:
            return done
        done += n
        yield done


def overlay(a, grid, size=900):
    """The image with the proposed cut drawn on it, one box per cell.

    "Is this a sheet" and "is *this* the cut" are different questions, and only
    the second one is answerable from a thumbnail - a banner and a strip of
    frames look identical until the gutters the detector found are drawn where
    it found them. /cuts asks a person the second question (entry 38).

    Upscaled by an integer factor first, like the gallery thumbnails: at native
    size a 64px sheet's gutters are one pixel wide and the outline covers the
    art it is asking about.
    """
    im = Image.fromarray(a).convert("RGBA")
    f = max(1, size // max(im.size))
    im = im.resize((im.width * f, im.height * f), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for y0, y1 in grid[0]:
        for x0, x1 in grid[1]:
            # inset by the scale factor so the box sits in the gutter rather
            # than over the first row of the sprite's own pixels
            d.rectangle([x0 * f, y0 * f, x1 * f - 1, y1 * f - 1],
                        outline=(255, 45, 149, 255), width=max(1, f // 2))
    return im


def verdict(db, row, a):
    """What this image is: a grid to cut on, SUSPECT, or 0 for not a sheet.

    Split out of run() because a sample cannot afford the pass's writes:
    `--redo` on a row that is still a sheet unsplits and re-cuts it, retiring
    its cells and creating new ids for them, and that re-ingest is the entire
    cost of entry 38. A probe asks this instead and writes nothing.
    """
    g = geometry(a, row["source"])
    if g != WEAK:
        return g
    # a small or one-dimensional lattice is the shape a banner, a comic
    # strip and a poster collage all make. Geometry cannot rule those
    # out — ask the embedding what the picture is. No vector (nothing
    # embedded yet, or `pad split` run on its own): geometry stands,
    # rather than the row waiting on a stage that may never fill it in.
    is_bg = _bg_mask(a)
    grid = _grid(a, is_bg)
    score = sheetness(db, row["id"])
    return grid if score is None or score >= SHEETNESS_MIN else SUSPECT


# `geometry`'s answer when only the image's vector can decide (see verdict).
WEAK = "weak"


def geometry(a, source=None):
    """`verdict` without the database: a grid, SUSPECT, 0, or WEAK.

    Everything but the sheetness vote is a function of the pixels, so `clean`
    answers it from the array it already holds and `split` is left only the
    weak lattices, which need the vector (clean.run). It was a decode of its
    own, on one thread of the pipeline parent: 23.2 rows/s against a backlog
    of 2.65M (2026-09-23).
    """
    fixed = SOURCE_GRIDS.get(source)
    if fixed:
        # no geometry, no sheetness vote: the source says what this is.
        return fixed_grid(a, *fixed)
    is_bg = _bg_mask(a)
    grid = _grid(a, is_bg)
    if not (grid and _plausible(a, is_bg, grid)):
        return SUSPECT if grid else 0
    return WEAK if _weak(grid) else grid


def run(db, limit=None, where="true", redo=False):
    """Judge every image not looked at yet. Yields (id, cells detected).

    Resumable on images.sheet: NULL is unexamined, 0 is "not a sheet" (or is a
    cell of one), -1 is "a grid was found but not trusted" — a suspected sheet,
    left whole and labelled as such for whatever is trained on this corpus —
    and n is the number of cells the grid has. Nothing is cut: the sheet stays
    one image — "sixteen character portraits in a grid" is a true caption for
    it — with `sheet` and `meta.grid` marking what it is (entry 74).
    """
    from . import ingest

    # `redo` re-examines what a previous detector already judged, rather than
    # clearing `sheet` and letting the normal query find it: the two are the
    # same set of rows either way, but leaving the flag alone keeps the rows
    # invisible to a pipeline splitting concurrently, which is otherwise a
    # second writer working the same queue. Cells are excluded by parentage —
    # they carry sheet=0 and must never be re-examined as sheets of their own.
    todo = ("i.sheet IS NOT NULL AND NOT EXISTS (SELECT 1 FROM image_side s"
            # jsonb_exists, not the `?` operator: db._sql rewrites a bare `?`
            # into a placeholder, and that is what it is for everywhere else.
            "   WHERE s.image_id = i.id AND jsonb_exists(s.meta, 'sheet_of'))"
            if redo else "i.sheet IS NULL")
    rows = db.execute(dupes.first(
        "SELECT i.id, i.path, i.clean_path, i.source, i.license FROM images i",
        f"{todo} AND i.clean_path IS NOT NULL AND ({where})", limit)).fetchall()
    from .util import imap
    byid = {r["id"]: r for r in rows}
    for id_, grid, err in imap(_geometry_job, [(r["id"], r["clean_path"], r["source"])
                                               for r in rows], chunksize=16):
        row = byid[id_]
        if err is not None:
            ingest.unusable(db, id_, f"cannot decode: {err}")
            continue
        if grid == WEAK:     # the one answer that needs the vector, and so the db
            grid = verdict(db, row, np.asarray(Image.open(row["clean_path"]).convert("RGBA")))
        if not isinstance(grid, tuple):
            db.execute("UPDATE images SET sheet=? WHERE id=?", (grid, row["id"]))
            db.commit()
            yield row["id"], grid
            continue
        yield row["id"], record_grid(db, row["id"], grid)


def _geometry_job(args):
    """Pool worker for `run`: (id, geometry, error). The decode and the lattice
    search were on one thread of the pipeline parent, 23.2 rows/s against a
    2.65M backlog (2026-09-23); a weak lattice comes back as WEAK for the
    parent to put to the vector."""
    id_, path, source = args
    try:
        return id_, geometry(np.asarray(Image.open(path).convert("RGBA")), source), None
    except Exception as e:
        return id_, None, str(e)


def cluster_variants(db, lo=0.80, hi=0.97, table="emb_image"):
    """Group images similar enough to be related but not similar enough to be
    duplicates — the same character from another angle, another frame, or in
    another palette."""
    from . import dupes      # streaming union-find, see components' docstring

    # a generator, not a list: at lo=0.80 the pair count is far past what fits
    return dupes.components((a, b) for a, b, s in dupes.semantic(db, table, threshold=lo)
                            if s < hi)


def record(db, clusters, kind):
    """Write clusters to the groups table and stamp members with the group id."""
    n = 0
    for members in clusters.values():
        gid = db.execute("INSERT INTO groups (kind) VALUES (?) RETURNING id",
                         (kind,)).fetchone()[0]
        db.executemany("INSERT INTO membership (image_id, group_id) VALUES (?,?)"
                       " ON CONFLICT DO NOTHING", [(m, gid) for m in members])
        n += 1
    db.commit()
    return n


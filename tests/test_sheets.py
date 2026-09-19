"""Sheet detection and splitting.

Two halves: the geometry has to land the cut on real cell boundaries, and the
detector has to refuse the pictures that merely look like a lattice. The trade
is deliberate and asymmetric — a missed sheet is recoverable, an artwork cut
into 30 strips is garbage in the corpus forever — so every "is not a sheet"
case below is a real image the detector once got wrong.

An LPC character sheet is the case that broke the pitch: ink bands wobble a
pixel either side, the min-diff pitch read 62 for a real 64, and the grid walked
off true until every cell held halves of two sprites.
"""
from pgvector import HalfVector
from _store import add, scratch, vec_table
import io
import json
import os
import sqlite3

import numpy as np
from PIL import Image

from pad import db as _db
from pad import groups, ingest
from pad.features import _as_uint32
from pad.groups import SUSPECT, detect_sheet, split, unsplit


def sheet(rows, cols, pitch, jitter=(0, 2, -2, 1)):
    """A sheet of `pitch`-sized cells, each holding a blob whose position
    inside its cell wobbles — which is what a drawn sprite does."""
    a = np.zeros((rows * pitch, cols * pitch, 4), np.uint8)
    for r in range(rows):
        for c in range(cols):
            dy, dx = jitter[(r + c) % len(jitter)], jitter[(r * 2 + c) % len(jitter)]
            y, x = r * pitch + pitch // 4 + dy, c * pitch + pitch // 4 + dx
            a[y:y + pitch // 2, x:x + pitch // 2] = 255
    return a


def opaque_sheet(rows, cols, cell=8, pitch=16, skip=()):
    """An opaque sheet whose cells are each a different two-tone blob.

    Two-tone and unique on purpose: a one-colour cell is "blank" to
    features.reject, and two identical cells are deduped away before they are
    written, so a naive fixture would silently test nothing.
    """
    a = np.zeros((rows * pitch, cols * pitch, 4), np.uint8)
    a[..., 3] = 255
    for r in range(rows):
        for c in range(cols):
            if (r, c) in skip:
                continue
            y, x = r * pitch + 4, c * pitch + 4
            a[y:y + cell, x:x + cell] = [200, 30, 30, 255]
            a[y, x] = [10, 20 * r + 5 * c, 90, 255]
    return a


# --- geometry ---------------------------------------------------------------

def test_pitch_does_not_drift():
    a = sheet(21, 13, 64)
    g = groups._grid(a, groups._bg_mask(a))
    assert g, "no grid found"
    assert g[0] == [(y, y + 64) for y in range(0, 21 * 64, 64)], g[0][:4]
    assert g[1] == [(x, x + 64) for x in range(0, 13 * 64, 64)], g[1][:4]


def test_few_bands_cut_on_the_cell_not_the_ink():
    a = sheet(2, 3, 32, jitter=(0, 1, -1, 0))   # tolerance scales with pitch
    g = groups._grid(a, groups._bg_mask(a), min_cells=4)
    assert g == ([(0, 32), (32, 64)], [(0, 32), (32, 64), (64, 96)]), g


def test_margin_sheet_is_not_snapped_through_its_sprites():
    """Cells offset from the canvas grid must not be snapped onto it: the
    divisor that tiles the axis would run straight through every sprite."""
    a = np.zeros((70, 70, 4), np.uint8)
    for r in range(2):
        for c in range(2):
            a[20 + r * 33:20 + r * 33 + 25, 20 + c * 33:20 + c * 33 + 25] = 255
    g = groups._grid(a, groups._bg_mask(a))
    ink = ~groups._bg_mask(a)
    for axis, bands in enumerate(g or ()):
        for s, e in bands[1:]:
            assert not ink.take(s - 1, axis).any() or not ink.take(s, axis).any(), \
                f"cut at {s} on axis {axis} runs through ink"


def test_grid_survives_holes():
    """An empty frame and a whole empty row leave no band behind; the pitch the
    other cells agree on has to put them back."""
    a = opaque_sheet(4, 4, skip=[(1, 1)] + [(2, c) for c in range(4)])
    rows, cols = detect_sheet(a)
    assert len(rows) == len(cols) == 4, (rows, cols)


def test_cut_spans_the_whole_frame():
    """8px of ink on a 16px pitch: the cut is the frame, gutter included."""
    rows, cols = detect_sheet(opaque_sheet(4, 4))
    assert len(rows) == len(cols) == 4
    assert all(e - s == 16 for s, e in rows + cols), (rows, cols)
    assert [s for s, _ in rows] == [0, 16, 32, 48], rows


# --- the pictures that are not sheets ---------------------------------------

def test_blank_canvas_is_not_a_sheet():
    a = np.dstack([np.zeros((32, 32, 3), np.uint8), np.full((32, 32), 255, np.uint8)])
    assert detect_sheet(a) is None


def test_cells_below_the_minimum_are_not_sprites():
    assert detect_sheet(opaque_sheet(2, 2, cell=2, pitch=8)) is None


def test_a_cut_up_gradient_is_only_caught_by_the_embedding():
    """16px columns of one colour: a 1xN lattice of 16x64 cells.

    Geometry alone does *not* reject this — the cell aspect is exactly
    MAX_CELL_ASPECT, and every cell carries identical ink, so all three tests in
    _plausible pass. It is `_weak` that catches the shape (1xN is what a banner,
    a comic strip and a cut-up gradient all make) and hands the decision to
    sheetness() in run(). Asserting that here, rather than that detect_sheet
    returns None, is the difference between testing the defence that exists and
    testing one that does not.
    """
    a = np.zeros((64, 256, 4), np.uint8)
    a[..., 3] = 255
    a[:, ::16] = [7, 7, 7, 255]
    grid = detect_sheet(a)
    assert grid is not None, "geometry alone finds this lattice"
    assert groups._weak(grid), "...and _weak must flag it for the embedding"


def test_cells_must_carry_comparable_ink():
    """Half the frames drawn full, half a speck in the corner — the shape a
    banner, a font specimen or a portrait against flat sky leaves behind."""
    a = opaque_sheet(4, 4)
    for r in range(2):
        for c in range(4):
            y, x = r * 16 + 4, c * 16 + 4
            a[y:y + 8, x:x + 8] = [0, 0, 0, 255]
            a[y:y + 2, x:x + 8] = [10, 20 * r + 5 * c, 90, 255]
    assert detect_sheet(a) is None


def test_a_grid_must_span_the_picture():
    """Two bands off a dashed border once found a 2x2 grid inside an 8x8 patch
    of a deer skull and cut the drawing up."""
    a = np.zeros((256, 256, 4), np.uint8)
    a[..., 3] = 255
    for y in (4, 12):
        for x in (4, 12):
            a[y:y + 8, x:x + 8] = [1, 2, y + x, 255]
    assert detect_sheet(a) is None


def test_irregular_pitch_is_a_picture():
    """Four blobs of the same size at four different spacings."""
    a = np.zeros((80, 80, 4), np.uint8)
    a[..., 3] = 255
    for y in (2, 20, 50, 74):
        a[y:y + 4, 10:14] = [9, 9, 9, 255]
    assert detect_sheet(a) is None


def test_weak_is_exactly_the_1xn_and_2x2_shapes():
    """Only those get the embedding asked about them; a 4x4 stands on geometry."""
    assert groups._weak(([(0, 8)], [(0, 8)] * 9))
    assert groups._weak(([(0, 8)] * 2, [(0, 8)] * 2))
    assert not groups._weak(([(0, 8)] * 4, [(0, 8)] * 4))


def test_verdict_is_run_without_the_writes():
    """The three answers run() acts on, from a decision that touches nothing.

    Entry 38's sample could not go through `pad split --redo`: on a row that is
    still a sheet that unsplits and re-cuts, retiring every cell and giving the
    new ones fresh ids, which is the cost the sample was measuring.
    """
    conn = scratch()    # no emb_image: sheetness abstains
    row = {"id": 1, "source": "test"}
    a = opaque_sheet(4, 4)
    assert groups.verdict(conn, row, a) == detect_sheet(a)
    blank = np.dstack([np.zeros((32, 32, 3), np.uint8),
                       np.full((32, 32), 255, np.uint8)])
    assert groups.verdict(conn, row, blank) == 0
    strip = np.zeros((128, 256, 4), np.uint8)   # 128x16 columns: a cut picture
    strip[..., 3] = 255
    strip[:, ::16] = [7, 7, 7, 255]
    assert groups.verdict(conn, row, strip) == SUSPECT
    strip = strip[:64]                          # ...at 64 tall the aspect passes,
    assert isinstance(groups.verdict(conn, row, strip), tuple)  # and with no
    # vector to veto the weak lattice, geometry stands - which is what the
    # entry-38 flips ride on, so it is asserted rather than assumed.


# --- the round trip through the db ------------------------------------------

def test_split_and_unsplit_round_trip(tmp):
    """A split lands three drawn cells in one group, is idempotent on a redo,
    and unsplit takes them back out of the corpus."""
    d = scratch()
    a = opaque_sheet(2, 2, skip=[(1, 1)])
    p = os.path.join(tmp, "s.png")
    Image.fromarray(a).save(p)
    pid = ingest.add(d, p, "test")
    d.execute("UPDATE images SET clean_path=path WHERE id=?", (pid,))
    row = d.execute("SELECT * FROM images WHERE id=?", (pid,)).fetchone()

    ids = split(d, row, a, detect_sheet(a), root=str(tmp))
    assert len(ids) == 3, "three drawn cells, the empty one dropped"
    # `group_id` was a column beside `variant_id`; membership is its own table
    # now, so a sheet and a recolour family are the same shape (redesign § 4).
    gid = d.execute("SELECT group_id FROM membership WHERE image_id=?",
                    (pid,)).fetchone()[0]
    assert [r[0] for r in d.execute(
        f"SELECT group_id FROM membership WHERE image_id IN ({','.join('?' * 3)})",
        ids)] == [gid] * 3
    assert d.execute("SELECT kind FROM groups WHERE id=?", (gid,)).fetchone()[0] == "sheet"
    assert d.execute("SELECT count(*) FROM membership WHERE group_id=?",
                     (gid,)).fetchone()[0] == 4      # the sheet and its three cells
    assert split(d, row, a, detect_sheet(a), root=str(tmp)) == ids, "redo is idempotent"
    cell = d.execute("SELECT meta FROM image_side WHERE image_id=?",
                     (ids[0],)).fetchone()[0]
    assert cell["sheet_of"] == pid

    # a tightened detector must take its old cells back out of the corpus
    assert unsplit(d, pid) == 3
    assert d.execute("SELECT count(*) FROM membership WHERE group_id=?",
                     (gid,)).fetchone()[0] == 0
    assert d.execute("SELECT count(*) FROM groups WHERE id=?", (gid,)).fetchone()[0] == 0
    assert d.execute("SELECT count(*) FROM images WHERE state <> 'live'"
                     ).fetchone()[0] == 3
    assert unsplit(d, pid) == 0, "nothing left to unsplit"


def test_the_embedding_can_veto_a_weak_grid(tmp):
    """A 2x2 the embedding calls a banner is labelled SUSPECT, not cut."""
    if not groups.PROMPTS.exists():
        import pytest
        pytest.skip("no cached sheet prompt vectors; run `pad split` once")
    d = scratch()
    a = opaque_sheet(2, 2, skip=[(1, 1)])
    p = os.path.join(tmp, "s.png")
    Image.fromarray(a).save(p)
    pid = ingest.add(d, p, "test")
    d.execute("UPDATE images SET clean_path=path WHERE id=?", (pid,))

    pos, _ = groups._prompt_vectors()
    vec_table(d, "emb_image", pos.shape[1])
    d.execute("INSERT INTO emb_image (image_id, v) VALUES (?, ?)",
              (pid, HalfVector(-pos[0])))          # as unlike a sheet
    assert list(groups.run(d, where=f"id={pid}")) == [(pid, SUSPECT)]
    assert d.execute("SELECT count(*) FROM image_side WHERE"
                     " meta->>'sheet_of' = ?", (str(pid),)).fetchone()[0] == 0


def test_bg_mask_agrees_with_the_slow_reference():
    """_bg_mask packs RGBA into uint32 for speed; it must give the same mask as
    the np.unique(..., axis=0) form it replaced."""
    a = opaque_sheet(4, 4)
    flat = a.reshape(-1, 4)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    packed, pcounts = np.unique(_as_uint32(flat), return_counts=True)
    assert (((a == colors[counts.argmax()]).all(-1))
            == (_as_uint32(flat) == packed[pcounts.argmax()]).reshape(64, 64)).all()

def test_a_fixed_source_grid_cuts_evenly():
    """`SOURCE_GRIDS` bypasses the gutter detector entirely, so the bands it
    hands `split` are the only thing standing between 48k turnarounds and cells
    cut off-centre. Even division, no gaps, no overlap."""
    import numpy as np

    rows, cols = groups.fixed_grid(np.zeros((128, 128, 4), np.uint8), 2, 2)
    assert rows == [(0, 64), (64, 128)] and cols == [(0, 64), (64, 128)]
    # odd sizes must still tile the whole image
    rows, cols = groups.fixed_grid(np.zeros((25, 9, 4), np.uint8), 2, 3)
    assert rows[0][0] == 0 and rows[-1][1] == 25 and cols[-1][1] == 9
    assert all(a[1] == b[0] for a, b in zip(cols, cols[1:]))


def test_overlay_draws_the_cut_it_is_asking_about():
    """/cuts is a person judging a grid they can see, so the boxes have to land
    on the gutters rather than near them."""
    a = np.zeros((32, 32, 4), np.uint8)
    a[..., 3] = 255
    im = groups.overlay(a, ([(0, 16), (16, 32)], [(0, 32)]), size=320)
    px = np.asarray(im)
    f = 320 // 32
    assert px.shape[0] == 32 * f
    pink = (255, 45, 149, 255)
    assert tuple(px[0, 0]) == pink                    # the top-left corner
    assert tuple(px[16 * f, 5]) == pink               # the row boundary
    assert tuple(px[8 * f, 5 * f]) != pink            # ...and not the middle


def test_cut_queue_asks_only_about_the_flips_that_create_rows(tmp_path,
                                                              monkeypatch):
    """The other half of the census is applied already, and a queue that asked
    about it would spend the reviewer's hour on the settled part of entry 38."""
    from pad import browse, db as dbmod

    (tmp_path / "sheet_flips.csv").write_text(
        "id,old,new\n1,not,4x5\n2,sheet,not\n3,suspected,1x8\n4,not,suspected\n")
    monkeypatch.setattr(dbmod, "STORE", tmp_path)
    browse.cut_queue.cache_clear()
    got = {it["id"]: it for it in browse.cut_queue()}
    assert set(got) == {1, 3}                         # no flip away from sheet
    assert got[1]["cells"] == 20 and not got[1]["weak"]
    assert got[3]["weak"]                             # a 1xN strip is the risk
    browse.cut_queue.cache_clear()


def test_regrid_queue_and_the_cut_on_disk(tmp_path, monkeypatch):
    """The re-grid half of entry 38 asks about *two* grids, so the page has to
    be able to draw the one that is not in the csv: `split` stores `meta.cell`
    and never the boxes it cut on, so the cells themselves are the only record
    of the cut on disk."""
    from pad import browse, db as dbmod

    (tmp_path / "sheet_regrid.csv").write_text(
        "id,disk,proposed\n7,2x2,2x3\n9,1x4,1x5\n")
    monkeypatch.setattr(dbmod, "STORE", tmp_path)
    browse.regrid_queue.cache_clear()
    got = {it["id"]: it for it in browse.regrid_queue()}
    assert got[7]["disk"] == "2x2" and got[7]["cells"] == 6
    assert got[9]["weak"]                      # a 1xN strip is still the risk
    browse.regrid_queue.cache_clear()

    # the mosaic: two cells of a 1x2 cut, back at their own (row, col)
    d = scratch()
    for c in (0, 1):
        p = tmp_path / f"cell{c}.png"
        a = np.full((8, 8, 4), 200, np.uint8)
        a[..., 3] = 255
        Image.fromarray(a).save(p)
        add(d, str(p), id=100 + c,
            meta=json.dumps({"sheet_of": 7, "cell": [0, c]}))
    d.commit()
    monkeypatch.setattr(dbmod, "connect", lambda *a, **k: d)
    browse.cutdisk_png.cache_clear()
    im = Image.open(io.BytesIO(browse.cutdisk_png(7, size=64)))
    f = 64 // 16
    assert im.size == (2 * (8 * f + f) + f, 8 * f + 2 * f)
    assert im.getpixel((0, 0))[:3] == (255, 45, 149)     # the gutter
    assert im.getpixel((f + 1, f + 1))[:3] == (200, 200, 200)   # a cell
    browse.cutdisk_png.cache_clear()

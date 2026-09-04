"""The recolour test is a proof, not a threshold, so the tests are its algebra.

Every image here is built in the test: what is being checked is that a palette
bijection cannot move `shape_sha` and that anything else can, which is a
property of the encoding rather than of any particular corpus.
"""
import numpy as np
import pytest
from PIL import Image

from pad import variants
from pad.db import connect

PAL = np.array([[20, 30, 40, 255], [200, 10, 10, 255],
                [10, 200, 10, 255], [0, 0, 0, 0]], np.uint8)


@pytest.fixture
def draw(tmp_path):
    rng = np.random.default_rng(0)
    art = rng.integers(0, 4, (16, 16), np.uint8)

    def make(name, palette=PAL, cells=None):
        p = tmp_path / f"{name}.png"
        Image.fromarray(palette[art if cells is None else cells], "RGBA").save(p)
        return str(p)

    make.art = art
    return make


def test_a_palette_bijection_cannot_move_the_shape_hash(draw):
    a = draw("a")
    b = draw("b", PAL[[2, 3, 0, 1]])            # same drawing, colours permuted
    sa, sb = variants.signature(a), variants.signature(b)
    assert sa[1] == sb[1], "a recolour is not a different shape"
    assert sa[0] != sb[0], "...but it is different pixels"
    assert variants.relation(a, b)[0] == "recolour"


def test_one_moved_pixel_does_move_it(draw):
    art = draw.art.copy()
    art[3, 3] = (art[3, 3] + 1) % 4
    a, c = draw("a"), draw("c", cells=art)
    assert variants.signature(a)[1] != variants.signature(c)[1]
    kind, dpix, dalpha = variants.relation(a, c)
    assert kind is None and 0 < dpix < 0.01


def test_a_copy_is_a_copy_however_it_was_encoded(draw):
    a, d = draw("a"), draw("d")
    assert variants.signature(a)[0] == variants.signature(d)[0]
    assert variants.relation(a, d)[0] == "copy"


def test_a_recolour_that_merges_two_shades_is_still_a_recolour(draw):
    """Not a bijection, so it has no canonical form to hash - only the pairwise
    test can see it, which is why `relation` exists beside `signature`."""
    merged = PAL.copy()
    merged[2] = merged[1]                        # green becomes the same red
    a, m = draw("a"), draw("m", merged)
    assert variants.signature(a)[1] != variants.signature(m)[1]
    assert variants.relation(a, m)[0] == "recolour-merged"


def test_a_different_canvas_is_its_own_answer(draw, tmp_path):
    a = draw("a")
    p = tmp_path / "wide.png"
    Image.fromarray(PAL[draw.art[:, :8]], "RGBA").save(p)
    assert variants.relation(a, str(p))[0] == "different canvas"


def test_fill_is_resumable_and_a_broken_file_leaves_the_pending_set(draw, tmp_path):
    """A row that can never be computed has to leave the pending set, or the
    cheapest stage with work never finishes and starves everything below it."""
    db = connect(":memory:")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    for i, p in enumerate((draw("a"), draw("b", PAL[[1, 0, 3, 2]]), str(bad)), 1):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash, clean_path) VALUES"
            " (?,?,'x',0,16,16,1,4,'[]',0,0,'PNG',1,0,0,?)", (i, p, p))
    db.commit()
    assert len(variants.fill(db, limit=1)) == 1
    assert len(variants.fill(db)) == 2
    assert variants.fill(db) == [], "nothing may stay pending"
    assert db.execute("SELECT shape_sha FROM images WHERE id=3").fetchone()[0] == ""

    got = variants.group(db)
    assert got["variant"] == 1 and got["copy"] == 0
    fam = db.execute("SELECT variant_id, count(*) FROM images"
                     " WHERE variant_id IS NOT NULL GROUP BY 1").fetchall()
    assert [tuple(r) for r in fam] == [(fam[0][0], 2)], "the recolour pair, and only it"
    # the unreadable row carries "" and must not join a family with the others
    assert db.execute("SELECT variant_id FROM images WHERE id=3").fetchone()[0] is None


def test_an_integer_upscale_is_still_the_same_drawing(draw, tmp_path):
    """A sprite blown up 4x for a screenshot is the commonest reason a pair has
    two canvases. Taking every 4th pixel is the exact inverse, so the match
    after it is still a proof."""
    a = draw("a")
    big = tmp_path / "big.png"
    Image.fromarray(np.kron(PAL[draw.art], np.ones((4, 4, 1), np.uint8)),
                    "RGBA").save(big)
    assert variants.relation(a, str(big))[0] == "copy"
    # a recolour of the upscale is still a recolour
    rec = tmp_path / "rec.png"
    Image.fromarray(np.kron(PAL[[2, 3, 0, 1]][draw.art], np.ones((4, 4, 1), np.uint8)),
                    "RGBA").save(rec)
    assert variants.relation(a, str(rec))[0] == "recolour"
    # a crop is not, and must not be mistaken for one
    crop = tmp_path / "crop.png"
    Image.fromarray(PAL[draw.art[:8]], "RGBA").save(crop)
    assert variants.relation(a, str(crop))[0] == "different canvas"


def test_the_audit_and_the_selective_restore_agree_on_a_class(draw, tmp_path):
    """The audit is only useful if `pad restore` can act on one class of it:
    bringing back a recolour is the point, bringing back a true copy is not."""
    from pad import ingest, variants as v

    db = connect(":memory:")
    keeper, rec, cop = draw("keep"), draw("rec", PAL[[1, 0, 3, 2]]), draw("cop")
    db.execute(
        "INSERT INTO images (id, path, sha256, added_at, width, height,"
        " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
        " bytes, phash, dhash) VALUES (7,?,'x',0,16,16,1,4,'[]',0,0,'PNG',1,0,0)",
        (keeper,))
    for p in (rec, cop):
        ingest._reject(db, p, "duplicate of 7", "s", None)
    db.commit()

    assert v.audit(db) == 2
    got = dict(db.execute("SELECT path, relation FROM rejects"))
    assert got[rec] == "recolour" and got[cop] == "copy"
    assert v.audit(db) == 0, "an audited row must leave the pending set"

    back = [p for p, id_ in ingest.restore(db, "duplicate%", "recolour")]
    assert back == [rec], "only the class asked for"
    assert db.execute("SELECT count(*) FROM rejects").fetchone()[0] == 1


def test_a_retirement_whose_keeper_is_gone_is_counted_not_guessed(draw):
    """17% of this corpus's retirements point at a keeper that was itself
    retired later. There is nothing left to compare them with, and reporting
    them as 'not audited yet' would say the pass is unfinished forever."""
    from pad import ingest, variants as v

    db = connect(":memory:")
    ingest._reject(db, draw("orphan"), "duplicate of 999", "s", None)
    db.commit()
    assert v.audit(db) == 0
    assert dict(v.audit_summary(db))[
        "unauditable: the keeper was itself retired"] == 1


def test_a_flat_colour_has_no_shape_and_forms_no_family(tmp_path):
    """A constant image's index image is constant, so every flat tile of one
    size hashes alike. True by the definition - a red square *is* a recolour of
    a blue one - and useless: 79 unrelated 64x64 squares came out as one
    family."""
    from pad import variants as v

    def flat(name, rgba):
        p = tmp_path / f"{name}.png"
        Image.fromarray(np.tile(np.array(rgba, np.uint8), (8, 8, 1)), "RGBA").save(p)
        return str(p)

    red, blue = flat("red", [200, 0, 0, 255]), flat("blue", [0, 0, 200, 255])
    assert v.signature(red)[1] == "" and v.signature(blue)[1] == ""
    assert v.signature(red)[0] != v.signature(blue)[0], "still different pixels"

    db = connect(":memory:")
    for i, p in enumerate((red, blue), 1):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash, clean_path, true_colors) VALUES"
            " (?,?,'x',0,8,8,1,1,'[]',0,0,'PNG',1,0,0,?,1)", (i, p, p))
    db.commit()
    variants.fill(db)
    assert variants.group(db)["variant"] == 0


def _img(db, id_, path, **kw):
    cols = dict(id=id_, path=path, sha256="x", added_at=0, width=16, height=16,
                pixel_scale=1, n_colors=4, palette="[]", has_alpha=0,
                alpha_ratio=0, format="PNG", bytes=1, phash=0, dhash=0,
                clean_path=path, true_colors=4)
    cols.update(kw)
    db.execute(f"INSERT INTO images ({','.join(cols)}) VALUES"
               f" ({','.join('?' * len(cols))})", list(cols.values()))


def test_facets_are_inherited_through_the_view_and_never_copied(draw):
    """One copy of an answer, resolved at read time.

    Writing it into each member would make "attrs computed this" and "a
    sibling did" indistinguishable, which is what makes a re-run untargetable
    and a family split silently wrong.
    """
    db = connect(":memory:")
    a, b = draw("a"), draw("b", PAL[[1, 0, 3, 2]])
    _img(db, 1, a, artist_text="a goblin", style="8-bit sprite", medium="pixel art",
         objects='["goblin"]', time_of_day="night", mood="grim")
    _img(db, 2, b)
    db.commit()
    variants.fill(db)
    variants.group(db)

    rep = db.execute("SELECT rep, kind FROM groups").fetchone()
    assert rep[0] == 1 and rep[1] == "variant", "the one with artist text leads"

    got = dict(db.execute(
        "SELECT style, time_of_day FROM image_facets WHERE image_id=2").fetchone())
    assert got["style"] == "8-bit sprite", "a palette cannot change the style"
    assert got["time_of_day"] is None, "...but it is exactly what it can change"
    # and the member's own row is untouched, so the two stay distinguishable
    assert db.execute("SELECT style FROM images WHERE id=2").fetchone()[0] is None
    assert db.execute(
        "SELECT inherited FROM image_facets WHERE image_id=2").fetchone()[0] == 1
    # the inherited style is findable through the tag surface too
    assert db.execute("SELECT count(*) FROM image_tags WHERE image_id=2"
                      " AND kind='style'").fetchone()[0] == 1


def test_a_copy_inherits_everything_a_recolour_does_not(draw):
    db = connect(":memory:")
    a, b = draw("a"), draw("a2")          # identical pixels
    _img(db, 1, a, style="s", time_of_day="night", mood="grim", setting="forest")
    _img(db, 2, b)
    db.commit()
    variants.fill(db)
    assert variants.group(db)["copy"] == 1
    got = dict(db.execute("SELECT time_of_day, mood, setting FROM image_facets"
                          " WHERE image_id=2").fetchone())
    assert got == {"time_of_day": "night", "mood": "grim", "setting": "forest"}


def test_a_member_is_not_pending_for_attrs(draw):
    """The compute saving, as a clause over the columns the stage writes."""
    db = connect(":memory:")
    _img(db, 1, draw("a"))
    _img(db, 2, draw("b", PAL[[1, 0, 3, 2]]))
    for i in (1, 2):
        db.execute("INSERT INTO captions VALUES (?,'florence2','a thing',0)", (i,))
    db.commit()
    variants.fill(db)
    variants.group(db)
    sql = ("SELECT id FROM images i WHERE style IS NULL AND EXISTS"
           " (SELECT 1 FROM captions c WHERE c.image_id = i.id) AND "
           + variants.not_inherited())
    assert [r[0] for r in db.execute(sql)] == [1], "the rep only"


def test_parts_recovers_which_pixels_move_together(tmp_path):
    """A recolour family is a segmentation: colours that change as a set are a
    part, and the ones that never change are the outline."""
    art = np.array([[0, 0, 1, 1], [0, 2, 2, 1], [3, 3, 2, 2], [3, 3, 0, 0]], np.uint8)
    base = np.array([[0, 0, 0, 255], [200, 0, 0, 255],
                     [0, 200, 0, 255], [0, 0, 200, 255]], np.uint8)

    def save(name, pal):
        p = tmp_path / f"{name}.png"
        Image.fromarray(pal[art], "RGBA").save(p)
        return str(p)

    # colour 1 and colour 3 move together in one member; colour 2 alone in the
    # other; colour 0 (the outline) never moves.
    both = base.copy(); both[1] = [9, 9, 9, 255]; both[3] = [8, 8, 8, 255]
    mid = base.copy(); mid[2] = [7, 7, 7, 255]
    got = variants.parts([save("r", base), save("x", both), save("y", mid)])
    by = {tuple(p["varies_in"]): p for p in got}
    assert set(by) == {(), (0,), (1,)}
    assert by[()]["pixels"] == int((art == 0).sum()), "the constant part"
    assert len(by[(0,)]["colours"]) == 2, "two colours that change as a set"
    assert len(by[(1,)]["colours"]) == 1


def test_attach_finds_the_family_a_row_arrives_into(draw, tmp_path):
    """A recolour scraped after the corpus was grouped must not cost an `attrs` call.

    The corpus-wide `group()` runs when someone runs it; the scraper runs all
    the time. This is the incremental half - one row at a time, joining a
    family that already exists or forming one with a partner that was waiting -
    and what it has to preserve is `not_inherited`: exactly one member of a
    family is ever offered to the expensive stage.
    """
    db = connect(":memory:")

    def add(id_, path):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash, clean_path) VALUES"
            " (?,?,'x',0,16,16,1,4,'[]',0,0,'PNG',1,0,0,?)", (id_, path, path))
        db.commit()
        return variants.attach(db, variants.fill(db))

    pending = ("SELECT count(*) FROM images i WHERE "
               + variants.not_inherited())
    assert add(1, draw("a")) == 0, "one image is not a family"
    assert add(2, draw("b", PAL[[2, 3, 0, 1]])) == 1, "a recolour of #1"
    assert add(3, draw("c", PAL[[1, 0, 3, 2]])) == 1, "joins the family that exists"
    assert db.execute("SELECT size FROM groups").fetchone()[0] == 3
    assert db.execute(pending).fetchone()[0] == 1, "one member, not three"

    # the rep does not move when a member arrives: it has already been answered
    rep = db.execute("SELECT rep FROM groups").fetchone()[0]
    add(4, draw("d", PAL[[3, 2, 1, 0]]))
    assert db.execute("SELECT rep FROM groups").fetchone()[0] == rep

    # a different drawing forms nothing, and stays visible to the stage.
    # `cells` and not a permuted palette: relabelling the indices *is* the
    # recolour relation, so it would have joined the family, correctly.
    other = draw.art.copy()
    other[0, 0] = (other[0, 0] + 1) % 4
    add(5, draw("e", cells=other))
    assert db.execute(pending).fetchone()[0] == 2


def test_a_family_elects_the_member_that_has_already_been_answered(draw):
    """The restore's case: a recolour comes back beside the row that outlived it.

    Both are equally good subjects for `attrs`, but one has already been
    through it. Electing the other would throw that call away and buy the same
    facets a second time - which is the whole thing this mechanism exists to
    stop.
    """
    db = connect(":memory:")
    for i, (path, style) in enumerate(
            ((draw("keeper"), "16-bit"), (draw("back", PAL[[1, 0, 3, 2]]), None)), 1):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash, clean_path, style, artist_text) VALUES"
            " (?,?,'x',0,16,16,1,4,'[]',0,0,'PNG',1,0,0,?,?,'a cat')",
            (i, path, path, style))
    db.commit()
    variants.attach(db, variants.fill(db))
    assert db.execute("SELECT rep FROM groups").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM images i WHERE "
                      + variants.not_inherited()).fetchone()[0] == 1


def test_member_is_not_the_negation_of_not_inherited(draw):
    """Entry 17's /label queue asks for family members only, and an unsigned
    row is not one: it has no family *yet*. `NOT not_inherited()` returns it."""
    db = connect(":memory:")
    _img(db, 1, draw("a"))
    _img(db, 2, draw("b", PAL[[1, 0, 3, 2]]))
    _img(db, 3, draw("c"))            # left unsigned below
    db.commit()
    variants.fill(db, limit=2)
    variants.group(db)
    assert db.execute("SELECT count(*) FROM images WHERE shape_sha IS NULL"
                      ).fetchone()[0] == 1, "row 3 must stay unsigned"
    members = [r[0] for r in db.execute(
        "SELECT id FROM images i WHERE " + variants.member())]
    loose = [r[0] for r in db.execute(
        "SELECT id FROM images i WHERE NOT " + variants.not_inherited())]
    assert members == [2]
    assert 3 in loose and 3 not in members

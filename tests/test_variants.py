"""The recolour test is a proof, not a threshold, so the tests are its algebra.

Every image here is built in the test: what is being checked is that a palette
bijection cannot move `shape_sha` and that anything else can, which is a
property of the encoding rather than of any particular corpus.
"""

import os

from _store import add, fact, scratch
import numpy as np
import pytest
from PIL import Image

from pad import variants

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
    db = scratch()
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    for i, p in enumerate((draw("a"), draw("b", PAL[[1, 0, 3, 2]]), str(bad)), 1):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash, clean_path) VALUES (?, ?, 'x', now(), 16, 16, 1, 4, false, 0, 'PNG', 1, 0, 0, ?)", (i, p, p))
    db.commit()
    assert len(variants.fill(db, limit=1)) == 1
    assert len(variants.fill(db)) == 2
    assert variants.fill(db) == [], "nothing may stay pending"
    assert db.execute("SELECT shape_sha FROM images WHERE id=3").fetchone()[0] == ""

    got = variants.group(db)
    assert got["variant"] == 1 and got["copy"] == 0
    fam = db.execute("SELECT group_id, count(*) FROM membership"
                     " GROUP BY 1").fetchall()
    assert [tuple(r) for r in fam] == [(fam[0][0], 2)], "the recolour pair, and only it"
    # the unreadable row carries "" and must not join a family with the others
    assert not db.execute("SELECT 1 FROM membership WHERE image_id=3").fetchone()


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

    db = scratch()
    keeper, rec, cop = draw("keep"), draw("rec", PAL[[1, 0, 3, 2]]), draw("cop")
    add(db, keeper, id=7, width=16, height=16, n_colors=4)
    # the retirement is a state plus the edge that says what it was retired
    # against - the edge is what the audit joins, and it is keyed by id now.
    for id_, p in ((8, rec), (9, cop)):
        add(db, p, id=id_, width=16, height=16, n_colors=4,
            state="rejected", reason="duplicate of 7")
        db.execute("INSERT INTO dupe_edges (a_id, b_id, origin, at)"
                   " VALUES (?, 7, 'apply', now())", (id_,))
    db.commit()

    assert v.audit(db) == 2
    got = dict(db.execute("SELECT a_id, relation FROM dupe_edges"))
    assert got[8] == "recolour" and got[9] == "copy"
    assert v.audit(db) == 0, "an audited row must leave the pending set"

    back = [p for p, id_ in ingest.restore(db, "duplicate%", "recolour")]
    assert back == [rec], "only the class asked for"
    assert db.execute("SELECT count(*) FROM images WHERE state <> 'live'"
                      ).fetchone()[0] == 1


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

    db = scratch()
    for i, p in enumerate((red, blue), 1):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash, clean_path, true_colors) VALUES (?, ?, 'x', now(), 8, 8, 1, 1, false, 0, 'PNG', 1, 0, 0, ?, 1)", (i, p, p))
    db.commit()
    variants.fill(db)
    assert variants.group(db)["variant"] == 0


# The ten facet names, which are `image_facts` rows with source='attrs' now
# and were columns on `images` (redesign § 8). `image_facets` pivots them back.
FACETS = ("style", "medium", "perspective", "time_of_day", "setting", "mood",
          "objects", "characters", "items", "scenery")


def _img(db, id_, path, **kw):
    facets = {k: kw.pop(k) for k in list(kw) if k in FACETS}
    add(db, path, id=id_, width=16, height=16, n_colors=4,
        clean_path=path, true_colors=4, **kw)
    for attr, value in facets.items():
        db.execute(
            "INSERT INTO image_facts (image_id, attr, source, value, at)"
            " VALUES (?, ?, 'attrs', ?, now())", (id_, attr, value))


def test_facets_are_inherited_through_the_view_and_never_copied(draw):
    """One copy of an answer, resolved at read time.

    Writing it into each member would make "attrs computed this" and "a
    sibling did" indistinguishable, which is what makes a re-run untargetable
    and a family split silently wrong.
    """
    db = scratch()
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
    assert not db.execute("SELECT 1 FROM image_facts WHERE image_id=2"
                          " AND attr='style'").fetchone()
    assert db.execute(
        "SELECT inherited FROM image_facets WHERE image_id=2").fetchone()[0]
    # the inherited style is findable through the tag surface too
    assert db.execute("SELECT count(*) FROM content_tags WHERE image_id=2"
                      " AND kind='style'").fetchone()[0] == 1


def test_a_copy_inherits_everything_a_recolour_does_not(draw):
    db = scratch()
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
    db = scratch()
    _img(db, 1, draw("a"))
    _img(db, 2, draw("b", PAL[[1, 0, 3, 2]]))
    for i in (1, 2):
        db.execute("INSERT INTO captions VALUES (?,'florence2','a thing',now())", (i,))
    db.commit()
    variants.fill(db)
    variants.group(db)
    sql = ("SELECT id FROM images i WHERE NOT EXISTS (SELECT 1 FROM image_facts f"
           "  WHERE f.image_id = i.id AND f.attr = 'style') AND EXISTS"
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
    # the part cut out alone: its own pixels at their colour, the rest black
    im, box = variants.crop(save("r", base), by[(1,)]["colours"])
    assert box == (1, 1, 4, 3)
    assert (np.asarray(im) == np.where((art == 2)[1:3, 1:4, None], [0, 200, 0], 0)).all()
    assert variants.crop(save("r", base), ["#01020304"]) is None


def test_attach_finds_the_family_a_row_arrives_into(draw, tmp_path):
    """A recolour scraped after the corpus was grouped must not cost an `attrs` call.

    The corpus-wide `group()` runs when someone runs it; the scraper runs all
    the time. This is the incremental half - one row at a time, joining a
    family that already exists or forming one with a partner that was waiting -
    and what it has to preserve is `not_inherited`: exactly one member of a
    family is ever offered to the expensive stage.
    """
    db = scratch()

    def add(id_, path):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash, clean_path) VALUES (?, ?, 'x', now(), 16, 16, 1, 4, false, 0, 'PNG', 1, 0, 0, ?)", (id_, path, path))
        db.commit()
        return variants.attach(db, variants.fill(db))

    pending = ("SELECT count(*) FROM images i WHERE "
               + variants.not_inherited())
    assert add(1, draw("a")) == 0, "one image is not a family"
    assert add(2, draw("b", PAL[[2, 3, 0, 1]])) == 1, "a recolour of #1"
    assert add(3, draw("c", PAL[[1, 0, 3, 2]])) == 1, "joins the family that exists"
    assert db.execute("SELECT count(*) FROM membership").fetchone()[0] == 3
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
    db = scratch()
    for i, (path, style) in enumerate(
            ((draw("keeper"), "16-bit"), (draw("back", PAL[[1, 0, 3, 2]]), None)), 1):
        add(db, path, id=i, width=16, height=16, n_colors=4, clean_path=path,
            artist_text="a cat")
        if style:
            fact(db, i, "style", style)
    db.commit()
    variants.attach(db, variants.fill(db))
    assert db.execute("SELECT rep FROM groups").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM images i WHERE "
                      + variants.not_inherited()).fetchone()[0] == 1


def test_member_is_not_the_negation_of_not_inherited(draw):
    """Entry 17's /label queue asks for family members only, and an unsigned
    row is not one: it has no family *yet*. `NOT not_inherited()` returns it."""
    db = scratch()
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


# `test_a_retirement_whose_keeper_is_gone_is_counted_not_guessed` was here:
# `audit_summary` had to report those apart, because a keeper that had itself
# been retired left its edge unjoinable and the retirement unauditable. Its row
# is still there now, so the case does not exist - see `variants.audit`.


def test_relation_sees_a_rewritten_file(tmp_path, draw):
    """`relation` caches decodes, and `clean` rewrites files under their own
    name - so the cache is keyed on the stat, not the path."""
    a = draw("a")
    b = draw("b", cells=np.roll(draw.art, 1, 0))
    assert variants.relation(a, b)[0] != "copy"
    Image.fromarray(PAL[draw.art], "RGBA").save(b)          # b is now a copy of a
    os.utime(b, (0, 0))
    assert variants.relation(a, b)[0] == "copy"


def test_a_member_reads_its_own_tags_and_its_reps_merge_without_colour():
    t = variants.family_text("A red slime on a grey stone floor.",
                             "slime, robot, green skin, colored skin, lance",
                             "slime, knight")
    assert t == "robot, lance. A slime on a stone floor."
    assert variants.family_text("A blue knight.", None, None) == "A knight."


def test_a_colour_goes_with_the_phrase_built_around_it():
    u = variants.uncoloured
    assert u("Wearing a blue outfit with red and gold accents and boots.") \
        == "Wearing an outfit and boots."
    assert u("A slime in shades of green and light blue, on a floor.") == "A slime, on a floor."
    assert u("A blue-haired girl in a light pink dress.") == "A girl in a dress."
    assert u("A unicorn on a dark background.") == "A unicorn on a dark background."
    assert u("A sword rendered in red and gold tones.") == "A sword."
    assert u("A garden with a vibrant color palette dominated by reds, greens, and whites.") \
        == "A garden."
    # § 14hd's residue: a predicate, a scheme, hints, a quote, a palette with no colour
    assert u("Its body is green with purple accents, featuring horns.") \
        == "Its body, featuring horns."
    assert u("Squares in a gray and white color scheme with hints of orange, and a head.") \
        == "Squares, and a head."
    assert u("A rocket with 'RED ROCKET' in yellow text.") == "A rocket with 'RED ROCKET' in text."
    assert u("A flat style using a limited palette.") == "A flat style using a limited palette."
    assert u("A girl with blonde hair.") == "A girl with hair."


def test_the_colour_vocabulary_is_the_one_14hd_scored():
    from probes import recolour_caption as probe
    probe.colour_words("")
    assert variants.COLOUR_WORDS == probe.COLOUR_WORDS | set(probe.HUES)

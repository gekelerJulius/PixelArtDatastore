"""The store's front door: ingest filters what it cannot use, and duplicate
detection agrees across bytes, perceptual hash and embedding."""
import os

import numpy as np
from PIL import Image

from pad import dupes, ingest
from pad import db
from pad.db import connect


def make(tmp, name, arr):
    Image.fromarray(arr).save(f"{tmp}/{name}")


def test_ingest_and_dupes(tmp):
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (16, 16, 4), dtype=np.uint8); a[..., 3] = 255
    b = a.copy(); b[0, 0] = [0, 0, 0, 255]              # near-dupe: one pixel off
    c = rng.integers(0, 255, (16, 16, 4), dtype=np.uint8); c[..., 3] = 255

    for name, arr in (("a.png", a), ("a_copy.png", a), ("b.png", b), ("c.png", c)):
        make(tmp, name, arr)
    open(f"{tmp}/junk.png", "wb").write(b"not an image")

    db = connect(":memory:")
    results = dict((p.split("/")[-1], (i, e)) for p, i, e in ingest.add_dir(db, tmp))
    # a corrupt file is filtered, not raised and not an images row: it goes to
    # `rejects` with the reason, so a bad filter stays visible and reversible.
    assert results["junk.png"] == (None, None), results
    assert all(v[0] for k, v in results.items() if k != "junk.png"), results
    why = db.execute("SELECT reason FROM rejects WHERE path LIKE '%junk.png'").fetchone()
    assert why and why[0].startswith("unreadable:"), why
    assert ingest.add(db, f"{tmp}/a.png") is None, "re-ingest must be a no-op"

    ex = list(dupes.exact(db))
    assert len(ex) == 1 and ex[0][2] == 0.0, ex           # a.png == a_copy.png

    ids = {r["path"].split("/")[-1]: r["id"] for r in db.execute("SELECT id, path FROM images")}
    near = {(min(x, y), max(x, y)) for x, y, _ in dupes.near(db, threshold=8)}
    assert (min(ids["a.png"], ids["b.png"]), max(ids["a.png"], ids["b.png"])) in near, near
    assert (min(ids["a.png"], ids["c.png"]), max(ids["a.png"], ids["c.png"])) not in near, near

    dupes.record(db, dupes.exact(db), "sha256")
    assert db.execute("SELECT count(*) FROM dupes").fetchone()[0] == 1

    # semantic side: three near-parallel vectors and one orthogonal
    from pad import embed
    v = np.array([[1, 0], [1, 0.05], [1, 0.3], [0, 1]], np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    all_ids = sorted(ids.values())[:4]
    embed.store(db, "emb_image", all_ids, v)
    pairs = {(a, b): s for a, b, s in dupes.semantic(db, threshold=0.99)}
    assert set(pairs) == {(all_ids[0], all_ids[1])}, pairs      # only the 0.999 pair
    assert all(a < b for a, b in pairs), "upper triangle only, no self-pairs"
    loose = {(a, b) for a, b, _ in dupes.semantic(db, threshold=0.9)}
    assert loose == {(all_ids[0], all_ids[1]), (all_ids[0], all_ids[2]),
                     (all_ids[1], all_ids[2])}, loose
    assert not [p for p in dupes.semantic(db, threshold=1.01)], "nothing passes cos>1"
    print("ok")


def test_unusable(tmp):
    """A file a stage cannot read must leave the pending set, one way or another.

    Both directions matter: a truncated derived PNG is repairable and must come
    back for another clean, while a broken original is not and must land in
    `rejects`. Either way the row stops being pending - leaving it is what
    stalled the whole pipeline on one 0-byte file.
    """
    a = np.zeros((16, 16, 4), np.uint8); a[..., 3] = 255; a[0, 0] = [255, 0, 0, 255]
    make(tmp, "u.png", a)
    db = connect(":memory:")
    id_ = ingest.add(db, f"{tmp}/u.png")

    derived = f"{tmp}/u-derived.png"
    open(derived, "wb").close()                      # the 0-byte crash artefact
    db.execute("UPDATE images SET clean_path=? WHERE id=?", (derived, id_))
    db.commit()
    assert ingest.unusable(db, id_, "cannot decode") == "recleaning"
    assert not os.path.exists(derived), "the unusable derived file is dropped"
    assert db.execute("SELECT clean_path FROM images WHERE id=?",
                      (id_,)).fetchone()[0] is None, "pending for clean again"

    # clean points a row at its own original when it fails, so the second round
    # sees clean_path == path and retires instead of looping forever.
    db.execute("UPDATE images SET clean_path=path WHERE id=?", (id_,))
    db.commit()
    assert ingest.unusable(db, id_, "cannot decode") == "retired"
    assert not db.execute("SELECT 1 FROM images WHERE id=?", (id_,)).fetchone()
    why = db.execute("SELECT reason FROM rejects WHERE path LIKE '%u.png'").fetchone()
    assert why and why[0].startswith("unreadable:"), why
    assert ingest.unusable(db, id_, "gone") is None, "a missing row is a no-op"
    print("ok: unusable heals a bad derived file and retires a bad original")



def test_image_tags_view_separates_content_from_provenance():
    """The view a downstream query is meant to use must not match an author."""
    con = db.connect(":memory:")
    con.execute(
        "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale,"
        " n_colors, palette, has_alpha, alpha_ratio, format, bytes, phash, dhash,"
        " style, objects, meta) VALUES"
        " (1,'a.png','x',0,16,16,1,4,'[]',0,0,'png',1,0,0,'flat','[\"robot\"]',"
        "  '{\"tags\":[\"space\"],\"author\":\"nobody\"}'),"
        " (2,'b.png','y',0,16,16,1,4,'[]',0,0,'png',1,0,0,'flat','[\"tree\"]',"
        "  '{\"tags\":[\"robot\"],\"author\":\"pixelrobot\",\"title\":\"robot\"}'),"
        " (3,'c.png','z',0,16,16,1,4,'[]',0,0,'png',1,0,0,'flat',NULL,NULL)")
    con.commit()
    rows = con.execute("SELECT image_id, kind FROM image_tags WHERE tag='robot'"
                       " ORDER BY 1").fetchall()
    assert [tuple(r) for r in rows] == [(1, "object"), (2, "source")]
    # the row with no objects and no meta must not break the json_each joins
    assert con.execute("SELECT count(*) FROM image_tags WHERE image_id=3"
                       " AND kind='style'").fetchone()[0] == 1


def test_ingest_gt(tmp):
    """A labelled tree becomes `dataset` captions, and merges onto what exists."""
    rng = np.random.default_rng(2)
    a = rng.integers(0, 255, (24, 24, 4), dtype=np.uint8); a[..., 3] = 255
    b = rng.integers(0, 255, (24, 24, 4), dtype=np.uint8); b[..., 3] = 255
    os.makedirs(f"{tmp}/gt/unit", exist_ok=True)
    os.makedirs(f"{tmp}/gt/icon", exist_ok=True)
    make(tmp, "gt/unit/goblin_archer.png", a)
    make(tmp, "gt/unit/knight_b.png", b)          # _b is a variant, not a subject
    make(tmp, "plain.png", a)                     # the same bytes, already ingested

    db = connect(":memory:")
    known = ingest.add(db, f"{tmp}/plain.png", source="scraped")
    got = {p.split("/")[-1]: i for p, i, e in ingest.add_gt(db, f"{tmp}/gt", "kw")}

    # the duplicate keeps its existing row rather than adding a second one: the
    # label lands on the image the rest of the pipeline already processed.
    assert got["goblin_archer.png"] == known, got
    assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 2

    caps = dict(db.execute("SELECT image_id, text FROM captions WHERE model='dataset'"))
    assert caps[known] == "goblin archer"
    assert caps[got["knight_b.png"]] == "knight"
    cls = dict(db.execute("SELECT id, json_extract(meta,'$.gt_class') FROM images"))
    assert cls[known] == "unit" and cls[got["knight_b.png"]] == "unit"


def test_retire_leaves_no_row_that_keeps_a_stage_pending(tmp):
    """`align` rows outlive their image, and neighbours pends on `align`.

    Every other stage's pending set is a query over `images`, so a retired row
    simply disappears from it. neighbours' is a query over `align`, so an align
    row left behind is an image that stage can never caption and never stops
    asking about - a GPU stage with a permanently non-empty pending set.
    """
    a = np.zeros((16, 16, 4), np.uint8); a[..., 3] = 255; a[0, 0] = [9, 9, 9, 255]
    make(tmp, "ret.png", a)
    con = connect(":memory:")
    id_ = ingest.add(con, f"{tmp}/ret.png")
    con.execute("INSERT INTO align VALUES (?,'florence2',0.01)", (id_,))
    con.execute("INSERT INTO verdicts VALUES (?,'florence2',0,0)", (id_,))
    con.execute("INSERT INTO captions VALUES (?,'florence2','a thing',0)", (id_,))
    con.execute("INSERT INTO captions VALUES (?,'gt-human','a knight',0)", (id_,))
    con.commit()

    row = con.execute("SELECT * FROM images WHERE id=?", (id_,)).fetchone()
    ingest.retire(con, row, "manual")
    for table, keep in (("images", 0), ("captions", 1), ("align", 0)):
        n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        assert n == keep, f"{table} still holds a row for a retired image"
    # ...but what a human typed survives it: the /label view writes a verdict
    # and a `gt-human` subject and then retires the image, and that judgement is
    # the scarcest data here - 868 rows against a caption table any pass rebuilds.
    assert con.execute("SELECT count(*) FROM verdicts").fetchone()[0] == 1
    assert con.execute("SELECT model FROM captions").fetchone()[0] == "gt-human"

    from pad import neighbors
    assert not con.execute(neighbors.PENDING).fetchall(), "still pending forever"


def test_retire_keeps_the_vector_it_forgets(tmp):
    """Entry 44, both halves: the vector survives the retirement, and nothing
    that reads the corpus can see that it did.

    `embed.forget` is right to clear `emb_image` - `dupes.vectors()` loads that
    table with no join to `images`, so a row left behind would make a retired
    image its own nearest neighbour forever. But forget was *all* that
    happened, and it destroyed 4,592 of 5,110 labelled suspect cards' vectors
    before this existed, leaving 4 positives against 484 keeps
    (docs/measured/pixels-and-sheets.md § 14co). The images a reject classifier needs as its
    positive class are exactly the ones retirement deletes, so both assertions
    are the point: kept, and kept somewhere inert.

    On a fresh store, because the invariant is only exact here - the live
    corpus carries 251 `emb_image` rows with no image, one batched embed pass
    that raced a retirement, which is older than this change and not its.
    """
    from pad import dupes, embed

    a = np.zeros((16, 16, 4), np.uint8); a[..., 3] = 255; a[0, 0] = [9, 9, 9, 255]
    b = np.zeros((16, 16, 4), np.uint8); b[..., 3] = 255; b[1, 1] = [7, 7, 7, 255]
    make(tmp, "gone.png", a)
    make(tmp, "stays.png", b)
    con = connect(":memory:")
    dead = ingest.add(con, f"{tmp}/gone.png")
    live = ingest.add(con, f"{tmp}/stays.png")
    dim = embed.IMAGE_MODELS["siglip2"][1]
    kept = np.full(dim, 0.5, np.float32)
    embed.store(con, "emb_image", [dead, live],
                np.stack([kept, np.full(dim, 0.25, np.float32)]))

    row = con.execute("SELECT * FROM images WHERE id=?", (dead,)).fetchone()
    ingest.retire(con, row, "manual")

    got = con.execute("SELECT embedding FROM emb_retired WHERE image_id=?",
                      (dead,)).fetchone()
    assert got, "the vector was forgotten with the row"
    assert np.array_equal(np.frombuffer(got[0], np.float32), kept), "and not intact"
    # retiring n images leaves n rows in emb_retired while the corpus loader
    # returns exactly the live count - entry 44's yardstick, as a test not a run
    assert con.execute("SELECT count(*) FROM emb_retired").fetchone()[0] == 1
    ids, _ = dupes.vectors(con, device="cpu")
    assert ids.tolist() == [live], "a retired image is still in the corpus"

    # retiring twice must not fail on the id it already wrote: `pad restore`
    # re-adds under a new id, and the old row is the historical label's only
    # join, so it is never deleted either.
    ingest.retire(con, con.execute(
        "SELECT * FROM images WHERE id=?", (live,)).fetchone(), "manual")
    assert con.execute("SELECT count(*) FROM emb_retired").fetchone()[0] == 2

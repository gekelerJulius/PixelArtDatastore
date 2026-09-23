"""The store's front door: ingest filters what it cannot use, and duplicate
detection agrees across bytes, perceptual hash and embedding."""

from _store import add, fact, scratch, vec_table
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

    db = scratch()
    results = dict((p.split("/")[-1], (i, e)) for p, i, e in ingest.add_dir(db, tmp))
    # a corrupt file is filtered, not raised: it lands as a non-live images row
    # carrying the reason, so a bad filter stays visible and reversible.
    assert results["junk.png"] == (None, None), results
    assert all(v[0] for k, v in results.items() if k != "junk.png"), results
    why = db.execute("SELECT reason FROM images WHERE path LIKE '%junk.png'"
                     " AND state <> 'live'").fetchone()
    assert why and why[0].startswith("unreadable:"), why
    assert ingest.add(db, f"{tmp}/a.png") is None, "re-ingest must be a no-op"

    ex = list(dupes.exact(db))
    assert len(ex) == 1 and ex[0][2] == 0.0, ex           # a.png == a_copy.png

    ids = {r["path"].split("/")[-1]: r["id"] for r in db.execute(
        "SELECT id, path FROM images WHERE state = 'live'")}
    near = {(min(x, y), max(x, y)) for x, y, _ in dupes.near(db, threshold=8)}
    assert (min(ids["a.png"], ids["b.png"]), max(ids["a.png"], ids["b.png"])) in near, near
    assert (min(ids["a.png"], ids["c.png"]), max(ids["a.png"], ids["c.png"])) not in near, near

    dupes.record(db, dupes.exact(db), "sha256")
    assert db.execute("SELECT count(*) FROM dupe_edges").fetchone()[0] == 1

    # semantic side: three near-parallel vectors and one orthogonal
    from pad import embed
    vec_table(db, "emb_image", 2)       # 2-d is enough to state the geometry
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
    state `unusable`. Either way the row stops being pending - leaving it is what
    stalled the whole pipeline on one 0-byte file.
    """
    a = np.zeros((16, 16, 4), np.uint8); a[..., 3] = 255; a[0, 0] = [255, 0, 0, 255]
    make(tmp, "u.png", a)
    db = scratch()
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
    # the row is still there under the same id - that is the whole point of
    # `state` - but it is out of every pending set, which is what `live` means.
    assert db.execute("SELECT state FROM images WHERE id=?",
                      (id_,)).fetchone()[0] == "unusable"
    why = db.execute("SELECT reason FROM images WHERE path LIKE '%u.png'").fetchone()
    assert why and why[0].startswith("unreadable:"), why
    assert ingest.unusable(db, 10 ** 9, "gone") is None, "a missing row is a no-op"
    print("ok: unusable heals a bad derived file and retires a bad original")



def test_content_tags_view_separates_content_from_provenance():
    """The view a downstream query is meant to use must not match an author."""
    con = scratch()
    for id_, meta in (
            (1, '{"tags":["space"],"author":"nobody"}'),
            (2, '{"tags":["robot"],"author":"pixelrobot","title":"robot"}'),
            (3, None)):
        add(con, f"{id_}.png", id=id_, meta=meta)
    fact(con, 1, "style", "flat"); fact(con, 1, "objects", '["robot"]')
    fact(con, 2, "style", "flat"); fact(con, 2, "objects", '["tree"]')
    fact(con, 3, "style", "flat")
    con.commit()
    rows = con.execute("SELECT image_id, kind FROM content_tags WHERE tag='robot'"
                       " ORDER BY 1").fetchall()
    assert [tuple(r) for r in rows] == [(1, "object"), (2, "source")]
    # the row with no objects and no meta must not break the jsonb lateral joins
    assert con.execute("SELECT count(*) FROM content_tags WHERE image_id=3"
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

    db = scratch()
    known = ingest.add(db, f"{tmp}/plain.png", source="scraped")
    got = {p.split("/")[-1]: i for p, i, e in ingest.add_gt(db, f"{tmp}/gt", "kw")}

    # the duplicate keeps its existing row rather than adding a second one: the
    # label lands on the image the rest of the pipeline already processed.
    assert got["goblin_archer.png"] == known, got
    assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 2

    caps = dict(db.execute("SELECT image_id, text FROM captions WHERE model='dataset'"))
    assert caps[known] == "goblin archer"
    assert caps[got["knight_b.png"]] == "knight"
    cls = dict(db.execute("SELECT image_id, meta->>'gt_class' FROM image_side"))
    assert cls[known] == "unit" and cls[got["knight_b.png"]] == "unit"


def test_retire_leaves_no_row_that_keeps_a_stage_pending(tmp):
    """A retired image leaves every pending set, and its vector leaves the corpus.

    Nothing is deleted any more - `state` replaced the `rejects` table and the
    `emb_retired` copy, so the row, the captions, the align rows and the vector
    all stay under the same id. That makes the old half of this test ("the
    vector survived the retirement") true by construction and the other half
    the only one worth asserting: every reader has to filter on `state`.

    neighbours is the sharp case. Every other stage pends over `images`, where
    the filter is unmissable; neighbours pends over `align`, and an align row
    whose image is retired is an image that stage can never caption and never
    stops asking about - a GPU stage with a permanently non-empty pending set.

    `dupes.vectors()` is the same shape: it loads `emb_image` and a retired row
    left in it is its own nearest neighbour forever. 4,592 of 5,110 labelled
    suspect cards lost their vector to the delete that used to prevent that
    (docs/measured/pixels-and-sheets.md § 14co); the filter costs nothing and
    keeps them.
    """
    from pad import dupes, embed, neighbors

    a = np.zeros((16, 16, 4), np.uint8); a[..., 3] = 255; a[0, 0] = [9, 9, 9, 255]
    b = np.zeros((16, 16, 4), np.uint8); b[..., 3] = 255; b[1, 1] = [7, 7, 7, 255]
    make(tmp, "gone.png", a)
    make(tmp, "stays.png", b)
    con = scratch()
    dead = ingest.add(con, f"{tmp}/gone.png")
    live = ingest.add(con, f"{tmp}/stays.png")
    dim = embed.IMAGE_MODELS["siglip2"][1]
    kept = np.full(dim, 0.5, np.float32)
    embed.store(con, "emb_image", [dead, live],
                np.stack([kept, np.full(dim, 0.25, np.float32)]))
    con.execute("INSERT INTO align VALUES (?,'florence2',0.01)", (dead,))
    con.execute("INSERT INTO verdicts VALUES (?,'florence2',false,now())", (dead,))
    con.execute("INSERT INTO captions VALUES (?,'gt-human','a knight',now())", (dead,))
    con.commit()

    row = con.execute("SELECT * FROM images WHERE id=?", (dead,)).fetchone()
    ingest.retire(con, row, "manual")

    assert not neighbors.flagged(con), "still pending forever"
    ids, _ = dupes.vectors(con, device="cpu")
    assert ids.tolist() == [live], "a retired image is still in the corpus"

    # ...and every one of those rows is still there, under the same id, which
    # is what makes the retirement reversible and the human judgement keepable.
    for table in ("captions", "align", "verdicts", "emb_image"):
        assert con.execute(f"SELECT count(*) FROM {table} WHERE image_id=?",
                           (dead,)).fetchone()[0] >= 1, table
    assert con.execute("SELECT count(*) FROM images").fetchone()[0] == 2

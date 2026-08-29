"""The store's front door: ingest filters what it cannot use, and duplicate
detection agrees across bytes, perceptual hash and embedding."""
import os

import numpy as np
from PIL import Image

from pad import dupes, ingest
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
    a = np.zeros((8, 8, 4), np.uint8); a[..., 3] = 255; a[0, 0] = [255, 0, 0, 255]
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


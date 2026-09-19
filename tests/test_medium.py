"""The medium round on a store built here: labels, fit, score, deal, resume."""
from pgvector import HalfVector
from _store import NOW, add, scratch, vec_table
import numpy as np

from pad import embed, medium
from pad.db import connect

DIM = 1152


def _image(db, i, source="s", medium_=None):
    # embedded_at, because the corpus pass reads "live and embedded" off the
    # core now rather than joining emb_image (redesign § 5)
    add(db, f"/{i}.png", id=i, source=source, clean_path=f"/{i}.png",
        human_medium=medium_, shape_sha="", embedded_at=NOW)


def test_labels_take_the_strongest_answer():
    db = scratch()
    for i, hm in ((1, None), (2, None), (3, "3d render"), (4, "unclear"), (5, None)):
        _image(db, i, medium_=hm)
    db.executemany("INSERT INTO verdicts VALUES (?,?,?,now())", [
        (1, "reject_suspect", True),                                    # a keep: pixel art
        (2, "reject_suspect", True), (2, "reject_suspect:notpix", False),  # `p`: no kind
        (3, "reject_suspect", True), (3, "reject_suspect:notpix", False),  # `p` with a chip
        (4, "is_pixel_art", False),                                     # 'unclear' is no vote
        (5, "reject_suspect", False)])                                  # a reject says nothing
    assert medium.labels(db) == {1: (1, None), 2: (0, None), 3: (0, "3d render")}


def test_a_round_fits_scores_deals_and_the_pipeline_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(medium, "MODELS", tmp_path / "models")
    monkeypatch.setattr(medium, "LOCK", tmp_path / "lock")
    rng = np.random.default_rng(0)
    centre = {k: rng.normal(size=DIM) for k in ("pixel art", "photograph", "3d render")}
    monkeypatch.setattr(embed, "query_text", staticmethod(
        lambda s: np.eye(DIM, dtype=np.float32)[:len(s)]))

    db = scratch()
    vec_table(db, "emb_image", DIM)

    def deal_one(i, kind, label):
        v = centre[kind] + rng.normal(size=DIM) * 0.5
        _image(db, i, medium_=kind if label and kind != "pixel art" else None)
        if label and kind == "pixel art":
            db.execute("INSERT INTO verdicts VALUES (?, 'reject_suspect', true, now())", (i,))
        db.execute("INSERT INTO emb_image (image_id, v) VALUES (?,?)",
                   (i, HalfVector(v / np.linalg.norm(v))))

    kinds = ["pixel art"] * 3 + ["photograph", "3d render"]
    for i in range(1, 401):
        deal_one(i, kinds[i % 5], label=i <= 250)
    db.commit()

    name, cards = medium.next_round(db)
    assert name == "v1" and cards > 0
    m = medium.load("v1")
    assert m["kinds"] == ["3d render", "photograph"] and m["report"]["auc"] > 0.95
    got = dict(db.execute("SELECT image_id, value FROM image_facts WHERE attr = ?", (medium.KIND,)))
    assert len(got) == 400
    # the unlabelled half is named right from its cluster
    assert sum(got[i] == kinds[i % 5] for i in range(251, 401)) >= 145
    # no card for an image a person already answered
    carded = {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = ?", (medium.CARD,))}
    labelled = set(medium.labels(db))
    assert carded and not carded & labelled
    assert medium.pending(db) == cards
    assert medium.next_round(db) is None            # unanswered cards hold the next one

    assert list(medium.run(db)) == []               # everything scored
    deal_one(401, "photograph", label=False)
    db.commit()
    assert list(medium.run(db)) == [(1, 1)]
    assert db.execute("SELECT value FROM image_facts WHERE image_id = 401 AND attr = ?",
                      (medium.KIND,)).fetchone()[0] == "photograph"

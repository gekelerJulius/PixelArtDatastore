"""The medium round on a store built here: labels, fit, score, deal, resume."""
import numpy as np

from pad import embed, medium
from pad.db import connect, vec_table

DIM = 1152


def _image(db, i, source="s", medium_=None):
    db.execute("INSERT INTO images (id, path, sha256, source, added_at, width, height,"
               " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format, bytes,"
               " phash, dhash, clean_path, human_medium, shape_sha) VALUES"
               " (?,?,'x',?,0,8,8,1,4,'[]',0,0.0,'PNG',1,0,0,?,?,'')",
               (i, f"/{i}.png", source, f"/{i}.png", medium_))


def test_labels_take_the_strongest_answer():
    db = connect(":memory:")
    for i, hm in ((1, None), (2, None), (3, "3d render"), (4, "unclear"), (5, None)):
        _image(db, i, medium_=hm)
    db.executemany("INSERT INTO verdicts VALUES (?,?,?,0)", [
        (1, "reject_suspect", 1),                                        # a keep: pixel art
        (2, "reject_suspect", 1), (2, "reject_suspect:notpix", 0),       # `p`: not, no kind
        (3, "reject_suspect", 1), (3, "reject_suspect:notpix", 0),       # `p` with a chip
        (4, "is_pixel_art", 0),                                          # 'unclear' is no vote
        (5, "reject_suspect", 0)])                                       # a reject says nothing
    assert medium.labels(db) == {1: (1, None), 2: (0, None), 3: (0, "3d render")}


def test_a_round_fits_scores_deals_and_the_pipeline_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(medium, "MODELS", tmp_path / "models")
    monkeypatch.setattr(medium, "LOCK", tmp_path / "lock")
    rng = np.random.default_rng(0)
    centre = {k: rng.normal(size=DIM) for k in ("pixel art", "photograph", "3d render")}
    monkeypatch.setattr(embed, "query_text", staticmethod(
        lambda s: np.eye(DIM, dtype=np.float32)[:len(s)]))

    db = connect(":memory:")
    vec_table(db, "emb_image", DIM)

    def add(i, kind, label):
        v = centre[kind] + rng.normal(size=DIM) * 0.5
        _image(db, i, medium_=kind if label and kind != "pixel art" else None)
        if label and kind == "pixel art":
            db.execute("INSERT INTO verdicts VALUES (?, 'reject_suspect', 1, 0)", (i,))
        db.execute("INSERT INTO emb_image (image_id, embedding) VALUES (?,?)",
                   (i, (v / np.linalg.norm(v)).astype(np.float32).tobytes()))

    kinds = ["pixel art"] * 3 + ["photograph", "3d render"]
    for i in range(1, 401):
        add(i, kinds[i % 5], label=i <= 250)
    db.commit()

    name, cards = medium.next_round(db)
    assert name == "v1" and cards > 0
    m = medium.load("v1")
    assert m["kinds"] == ["3d render", "photograph"] and m["report"]["auc"] > 0.95
    got = dict(db.execute("SELECT image_id, value FROM image_probes WHERE attr = ?", (medium.KIND,)))
    assert len(got) == 400
    # the unlabelled half is named right from its cluster
    assert sum(got[i] == kinds[i % 5] for i in range(251, 401)) >= 145
    # no card for an image a person already answered
    carded = {i for i, in db.execute("SELECT image_id FROM image_probes WHERE attr = ?", (medium.CARD,))}
    labelled = set(medium.labels(db))
    assert carded and not carded & labelled
    assert medium.pending(db) == cards
    assert medium.next_round(db) is None            # unanswered cards hold the next one

    assert list(medium.run(db)) == []               # everything scored
    add(401, "photograph", label=False)
    db.commit()
    assert list(medium.run(db)) == [(1, 1)]
    assert db.execute("SELECT value FROM image_probes WHERE image_id = 401 AND attr = ?",
                      (medium.KIND,)).fetchone()[0] == "photograph"

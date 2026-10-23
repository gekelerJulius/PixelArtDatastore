"""The medium round on a store built here: labels, fit, score, deal, resume."""
from pgvector import HalfVector
from _store import NOW, add, scratch, vec_table
import json
import numpy as np

from pad import embed, medium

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
        (4, "is_pixel_art", False),          # the old 'unclear' folds to not-pixel-art
        (5, "reject_suspect", False)])                                  # a reject says nothing
    # the nine-value answer stays the kind head's label; only the binary half
    # is folded (medium.fold), and borderline is a negative like any other
    assert medium.labels(db) == {1: (1, None), 2: (0, None), 3: (0, "3d render"),
                                 4: (0, "unclear")}
    db.execute("UPDATE images SET human_medium = ? WHERE id = 4", (medium.BORDER,))
    assert medium.labels(db)[4] == (0, medium.BORDER)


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
    # MIN_KIND borderline answers: a negative for the pixel head and never a
    # kind, or `caption` would open with the word
    db.execute("UPDATE images SET human_medium = ? WHERE id = ANY(?)",
               (medium.BORDER, [5, 55, 105, 155, 205]))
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


def test_deal_gate_can_deal_a_band_rather_than_a_prefix():
    """`floor` is what lets a cut above 0.05 be measured: the sub-gate pool is
    already labelled, so a prefix deal re-asks questions we have answers to."""
    db = scratch()
    for i, p in ((1, 0.01), (2, 0.07), (3, 0.15), (4, 0.60)):
        _image(db, i)
        db.execute("INSERT INTO image_facts VALUES (?,?,'siglip2','',?,now())",
                   (i, medium.PIX, p))
    db.commit()
    medium.deal_gate(db, n=10, cut=0.2, floor=0.05)
    carded = {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = ?",
                                     (medium.CARD,))}
    assert carded == {2, 3}


def _gate_store(pix_per_band):
    """A store whose `:random` cards say half the corpus is pixel art, and whose
    `:gate` cards answer `pix_per_band[band]` of 200 as pixel art."""
    db = scratch()
    i = 0
    for lo, hi in list(zip(medium.EDGES, medium.EDGES[1:]))[:4]:
        for j in range(200):                    # a card, answered
            i += 1
            hm = medium.PIXEL if j < pix_per_band.get(lo, 0) else "photograph"
            _image(db, i, medium_=hm)
            db.execute("INSERT INTO image_facts VALUES (?,?,'siglip2','',?,now())",
                       (i, medium.PIX, (lo + hi) / 2))
            db.execute("INSERT INTO image_facts VALUES (?,?,'siglip2',?,1,now())",
                       (i, medium.CARD, json.dumps({"stratum": "v1:gate", "kind": "gate",
                                                    "pix": (lo + hi) / 2})))
        for _ in range(10):                     # unanswered, so retirable
            i += 1
            _image(db, i)
            db.execute("INSERT INTO image_facts VALUES (?,?,'siglip2','',?,now())",
                       (i, medium.PIX, (lo + hi) / 2))
    for j in range(40):                         # the population denominator
        i += 1
        _image(db, i, medium_=medium.PIXEL if j < 20 else "photograph")
        db.execute("INSERT INTO image_facts VALUES (?,?,'siglip2',?,1,now())",
                   (i, medium.CARD, json.dumps({"stratum": "v1:random", "kind": "random"})))
    db.commit()
    return db


def test_the_gate_retires_on_recall_and_borderline_is_not_a_cost():
    # clean bands: the loss is a rounding error against LOSS, so it fires
    db = _gate_store({})
    medium.deal_gate(db, n=5, cut=0.05)             # the daily pass's fresh cards
    bands, lost_hi, share, done = medium.retire_gate(db, apply=True, cut=0.05)
    assert [b[0] for b in bands] == [0.0, 0.01, 0.02, 0.03]
    assert share < medium.LOSS and done == 35      # unanswered and not waiting on a card
    assert len(medium._gated(db, cut=0.05)) == 5
    assert medium.deal_gate(db, n=5, cut=0.05) == 0     # a day with no arrivals

    # the daily pass must not undo `pad restore`: a row brought back stays live
    db.execute("UPDATE images SET state='live', reason=NULL, retired_at=NULL")
    db.commit()
    assert medium.retire_gate(db, apply=True, cut=0.05)[3] == 0

    # borderline is retirable, so it must not count against the budget
    db = _gate_store({})
    db.execute("UPDATE images SET human_medium = ? WHERE human_medium = 'photograph'",
               (medium.BORDER,))
    db.commit()
    assert medium.retire_gate(db, cut=0.05)[2] == share

    # a band full of pixel art blows the budget and nothing moves
    db = _gate_store({0.03: 180})
    _, _, over, done = medium.retire_gate(db, apply=True, cut=0.05)
    assert over > medium.LOSS and done == 0
    assert len(medium._gated(db, cut=0.05)) == 40


def test_a_row_stamped_embedded_with_no_vector_goes_back_to_embed():
    """medium pends on embedded rows, so one with no stored vector would be
    asked for it forever and stall every stage cheaper than this one."""
    db = scratch()
    i = add(db, "/x/1.png", embedded_at=NOW)
    db.commit()
    list(medium.score(db, {"kinds": ["photo"]}, "m", [i]))
    assert db.execute("SELECT embedded_at FROM images WHERE id = ?", (i,)).fetchone()[0] is None

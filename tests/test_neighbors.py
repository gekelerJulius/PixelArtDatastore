"""The quorum rule: what several artists agree on, never what one of them said."""
from _store import scratch, vec_table
import numpy as np
import pytest

from pad import neighbors
from pad.db import connect


@pytest.fixture
def mem():
    db = scratch()
    vec_table(db, "emb_image", 4)
    # 1 and 2 point the same way, 3 nearly so, 4 the other way entirely
    vecs = {1: [1, 0, 0, 0], 2: [1, 0, 0, 0], 3: [.9, .44, 0, 0], 4: [0, 0, 0, 1]}
    for i, v in vecs.items():
        v = np.array(v, np.float32)
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash, meta) VALUES"
            " (?,?,'x',0,8,8,1,2,'[]',0,0,'png',1,0,0,?)",
            (i, f"/{i}.png", '{"title": "a tree golem"}'))
        db.execute("INSERT INTO emb_image VALUES (?,?)",
                   (i, (v / np.linalg.norm(v)).tobytes()))
    db.commit()
    return db


def test_topk_drops_self_and_anything_under_the_floor(mem):
    near = neighbors.topk(mem, [1], k=3, device="cpu")
    got = {n for n, _ in near[1]}
    assert 1 not in got                  # the self-match is not a neighbour
    assert got == {2, 3}                 # 4 is orthogonal, so below FLOOR


def test_one_artist_is_one_vote(mem):
    """A sheet's cells give 16 neighbours carrying one post's words. Counting
    that as 16 votes would hand the quorum to a single artist."""
    near = neighbors.topk(mem, [1], k=3, device="cpu")
    assert neighbors.texts(mem, near) == {1: ["a tree golem"]}


def test_below_quorum_never_asks(monkeypatch):
    calls = []
    monkeypatch.setattr(neighbors, "keywords", neighbors.keywords)
    monkeypatch.setattr("pad.attrs.ask", lambda *a, **k: calls.append(a) or "tree")
    assert neighbors.keywords(["ent", "groot"], quorum=3) == ""
    assert calls == []
    assert neighbors.keywords(["ent", "groot", "tree golem"], quorum=3) == "tree"
    assert len(calls) == 1


def test_none_is_an_answer_and_is_stored_as_empty(monkeypatch):
    monkeypatch.setattr("pad.attrs.ask", lambda *a, **k: "NONE")
    assert neighbors.keywords(["a", "b", "c"], quorum=3) == ""


def test_one_pack_does_not_vote_five_times():
    """Near-identical neighbour texts are one witness, not several.

    QUORUM counts sources that agree independently, and a sprite sheet whose
    titles differ by an index number was voting once per sprite. It also keeps
    the prompt out of the shape that aborts llama.cpp - two near-identical long
    lines crash it, and one digit of difference is not enough to save it
    (docs/measured/throughput.md § 7).
    """
    from pad.neighbors import _independent

    pack = "nature deer stag antlered animal {} v10 2026 03 25T19 14 54"
    got = _independent([pack.format(i) for i in ("095", "096", "097")]
                       + ["a knight with a red shield"])
    assert len(got) == 2, got
    assert got[1] == "a knight with a red shield"

    # genuinely different texts all survive
    texts = ["a red dragon", "a blue castle tileset", "an isometric town"]
    assert _independent(texts) == texts


def test_a_flagged_image_with_no_vector_still_leaves_the_pending_set(mem, monkeypatch):
    """PENDING is a query over `align`, and an align row outlives the vector.

    `clean` drops the stored vector whenever it rewrites the file (and `retire`
    used to leave the align row behind entirely), so a flagged image can reach
    this stage with nothing for the kNN to match. Skipping it left it pending
    for ever, which starves every stage below it.
    """
    monkeypatch.setattr("pad.embed.free_vram", lambda: None)
    monkeypatch.setattr("pad.attrs.ask", lambda *a, **k: "tree golem")
    for i in (1, 4):                      # 4 has no neighbour above FLOOR
        mem.execute("INSERT INTO align VALUES (?,'florence2',0.01)", (i,))
    mem.execute("DELETE FROM emb_image WHERE image_id=4")   # cleaned since
    mem.commit()

    got = dict((i, kw) for i, kw, err in neighbors.run(mem, device="cpu"))
    assert set(got) == {1, 4}, got
    assert got[4] == "", "no neighbours to quote is an answer, and is stored"
    assert not mem.execute(neighbors.PENDING).fetchall()

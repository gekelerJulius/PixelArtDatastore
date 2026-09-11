"""The text tower's batching. Offline: the model and tokenizer are stubbed."""
import numpy as np

from pad import embed


class _Batch(dict):
    """What a tokenizer returns: a mapping that can move to a device."""

    def __init__(self, ids):
        super().__init__(ids=ids)

    def to(self, device):
        return self


def test_query_text_chunks_and_keeps_order(monkeypatch):
    """A caller may hand in thousands of phrases; one forward per TEXT_BATCH."""
    sizes = []

    class Fake:
        def get_text_features(self, ids=None):
            sizes.append(len(ids))
            # one row per string, carrying its own index: order is checkable
            return np.array([[float(i), 1.0] for i in ids], np.float32)

    monkeypatch.setattr(embed, "_load", lambda name: (Fake(), None))
    monkeypatch.setattr(embed, "_text_tokenizer",
                        lambda name: lambda ss, **kw: _Batch([int(s) for s in ss]))
    monkeypatch.setattr(embed, "_norm", lambda x: x)
    monkeypatch.setattr(embed, "TEXT_BATCH", 4)

    out = embed.query_text([str(i) for i in range(10)])
    assert sizes == [4, 4, 2]
    assert [r[0] for r in out] == list(range(10))
    assert embed.query_text([]).shape == (0, 0)


def _store_with(images):
    """An in-memory store holding `images` = [(id, path)], no vectors."""
    from pad.db import connect
    d = connect(":memory:")
    for i, p in images:
        d.execute(
            "INSERT INTO images (id, path, clean_path, sha256, added_at, width,"
            " height, pixel_scale, n_colors, palette, has_alpha, alpha_ratio,"
            " format, bytes, phash, dhash)"
            " VALUES (?,?,?,?,0,32,32,1,8,'[]',0,0.0,'PNG',99,0,0)",
            (i, p, p, f"sha{i}"))
    d.commit()
    return d


def _fake_encoder(monkeypatch, seen, fail=()):
    """image_batches, stubbed: one vector per path, and `fail` never decodes.

    Full width: run_images builds the vec0 table at the model's real dimension,
    so a short vector is rejected by the column rather than by the code here.
    """
    dim = embed.IMAGE_MODELS["siglip2"][1]

    def batches(paths, batch=32, workers=4, model_name="siglip2"):
        for k in range(0, len(paths), batch):
            got = [p for p in paths[k:k + batch] if p not in fail]
            seen.extend(got)
            if got:
                # value encodes call order, so a replaced vector is detectable
                yield got, np.full((len(got), dim), float(len(seen)), np.float32)
    monkeypatch.setattr(embed, "image_batches", batches)


def test_redo_revisits_rows_that_already_have_a_vector(monkeypatch):
    """Entry 22: pending is 'has no row', so without `redo` nothing revisits a
    stale vector however it was made (docs/measured/embedder.md § 14l)."""
    d = _store_with([(1, "a.png"), (2, "b.png"), (3, "c.png")])
    seen = []
    _fake_encoder(monkeypatch, seen)

    assert [t for _, t, _ in embed.run_images(d, batch=2)][-1] == 3
    assert seen == ["a.png", "b.png", "c.png"]

    seen.clear()
    assert list(embed.run_images(d, batch=2)) == []      # all have vectors now
    assert seen == []

    seen.clear()
    list(embed.run_images(d, batch=2, redo=0))
    assert seen == ["a.png", "b.png", "c.png"]           # ...but redo revisits


def test_redo_replaces_in_place_and_never_deletes(monkeypatch):
    """The whole point of the watermark over `DELETE FROM emb_image`: every row
    holds a valid vector at every moment of the pass."""
    d = _store_with([(1, "a.png"), (2, "b.png")])
    seen = []
    _fake_encoder(monkeypatch, seen)
    list(embed.run_images(d, batch=2))
    before = d.execute("SELECT count(*) FROM emb_image").fetchone()[0]

    was = _vecs(d)

    counts = []
    for _ in embed.run_images(d, batch=1, redo=0):
        counts.append(d.execute("SELECT count(*) FROM emb_image").fetchone()[0])
    assert before == 2 and counts == [2, 2]   # never dipped, never grew

    # and the vectors actually moved. Counting rows alone passes even when
    # nothing is written: `INSERT OR REPLACE` on a vec0 table does not replace,
    # it raises, and the version of this that only counted rows would have sent
    # a 3.8h pass at a table it could not write to.
    assert _vecs(d).keys() == was.keys()
    assert all(_vecs(d)[i] != was[i] for i in was)


def _vecs(d):
    return {r[0]: r[1] for r in
            d.execute("SELECT image_id, embedding FROM emb_image")}


def test_redo_inserts_a_row_that_never_had_a_vector(monkeypatch):
    """`redo` is an id range, not a list of rows with vectors: a scrape landing
    inside the range, or a decode failure healed since, has no row to update."""
    d = _store_with([(1, "a.png"), (2, "b.png")])
    seen = []
    _fake_encoder(monkeypatch, seen)
    # id 2 is left unembedded rather than failed: a normal pass would retire a
    # row it cannot decode, which is the behaviour the previous test pins.
    list(embed.run_images(d, batch=1, where="id = 1"))
    assert set(_vecs(d)) == {1}

    seen.clear()
    list(embed.run_images(d, batch=2, redo=0))
    assert set(_vecs(d)) == {1, 2}              # one updated, one inserted
    assert seen == ["a.png", "b.png"]


def test_redo_watermark_resumes_where_it_stopped(monkeypatch):
    """`redo` is an id, not a bool, because 'has a row' cannot mean 'done'
    during a re-run - the same reason caption.run's redo is an epoch."""
    d = _store_with([(1, "a.png"), (5, "b.png"), (9, "c.png")])
    seen = []
    _fake_encoder(monkeypatch, seen)
    list(embed.run_images(d, batch=1))

    seen.clear()
    out = list(embed.run_images(d, batch=1, redo=0))
    assert [last for _, _, last in out] == [1, 5, 9]     # yielded resume points

    seen.clear()
    list(embed.run_images(d, batch=1, redo=5))           # resume after id 5
    assert seen == ["c.png"]


def test_redo_does_not_retire_a_row_that_fails_to_decode(monkeypatch):
    """A row being re-embedded already has a vector, so it starves nothing -
    and ingest.unusable would delete its clean file or retire it outright."""
    d = _store_with([(1, "a.png"), (2, "bad.png")])
    seen = []
    _fake_encoder(monkeypatch, seen)
    list(embed.run_images(d, batch=2))

    called = []
    monkeypatch.setattr(embed.ingest, "unusable",
                        lambda db, i, why: called.append(i))
    _fake_encoder(monkeypatch, seen, fail={"bad.png"})

    list(embed.run_images(d, batch=2, redo=0))
    assert called == []                                  # redo: leave it alone
    assert d.execute("SELECT count(*) FROM emb_image").fetchone()[0] == 2

    d.execute("DELETE FROM images WHERE id=2")
    d.execute(
        "INSERT INTO images (id, path, clean_path, sha256, added_at, width,"
        " height, pixel_scale, n_colors, palette, has_alpha, alpha_ratio,"
        " format, bytes, phash, dhash)"
        " VALUES (3,?,?,'sha3',0,32,32,1,8,'[]',0,0.0,'PNG',99,0,0)",
        ("bad.png", "bad.png"))
    d.commit()
    list(embed.run_images(d, batch=2))
    assert called == [3]                                 # normal pass: still retires

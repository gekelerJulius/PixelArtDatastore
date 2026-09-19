"""Training-pair selection. Offline: no model, no store, only the filter."""

from _store import scratch
import numpy as np
import pytest

from pad import db as dbmod, finetune


@pytest.fixture
def mem(tmp_path, monkeypatch):
    d = scratch()
    for i in range(1, 6):
        d.execute("INSERT INTO images (id, path, sha256, added_at, width, height,"
                  " pixel_scale, n_colors, palette, has_alpha, alpha_ratio,"
                  " format, bytes, phash, dhash) VALUES"
                  f" ({i},'p{i}','x',0,8,8,1,2,'[]',0,0,'png',1,0,0)")
    monkeypatch.setattr(finetune, "CACHE", tmp_path / "pairs.npz")
    return d


def write(cache, pairs):
    """pairs: (image_id, text_index, rank). One text per index."""
    np.savez(cache, ids=np.array([p[0] for p in pairs]),
             tix=np.array([p[1] for p in pairs]),
             rank=np.array([p[2] for p in pairs], np.float32),
             cos=np.zeros(len(pairs), np.float32),
             kinds=np.array(["title"] * len(pairs)),
             texts=np.array(["a sword", "a shield"], dtype=object))


def test_rank_filter_drops_the_ungrounded(mem):
    write(finetune.CACHE, [(1, 0, 0.99), (2, 0, 0.5), (3, 1, 0.95)])
    got = finetune.dataset(mem, rank_min=0.9)
    assert got == [("p1", "a sword"), ("p3", "a shield")]


def test_one_text_supervises_at_most_cap_images(mem):
    # the pack-blurb case: one string stamped on every sprite in the pack
    write(finetune.CACHE, [(i, 0, 0.9 + i / 100) for i in range(1, 6)])
    got = finetune.dataset(mem, rank_min=0.9, cap=2)
    # and it keeps the two it grounds *best*, not the two it happens to hit first
    assert got == [("p5", "a sword"), ("p4", "a sword")]


def test_a_smoke_run_does_not_land_on_the_real_model():
    """A --limit run once merged 50 steps over a 4,061-step model."""
    assert finetune.outdir(400) != finetune.outdir()
    assert finetune.outdir(None) == finetune.ADAPTER

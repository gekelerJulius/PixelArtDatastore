"""`finetune.dataset` refuses a pair cache that names an image no longer live:
2026-09-06's had half its pairs on retired rows by 2026-10-19 (TODO 152)."""
import numpy as np
import pytest

from pad import finetune


class Live:
    def __init__(self, ids):
        self.ids = ids

    def execute(self, sql):
        assert "state = 'live'" in sql
        return [(i, f"/x/{i}.png") for i in self.ids]


def cache(tmp_path, monkeypatch, ids):
    monkeypatch.setattr(finetune, "CACHE", tmp_path / "trainpairs.npz")
    np.savez_compressed(finetune.CACHE, ids=np.array(ids), tix=np.zeros(len(ids), int),
                        rank=np.ones(len(ids)), texts=np.array(["a cat"], dtype=object))


def test_a_cache_on_live_rows_reads(tmp_path, monkeypatch):
    cache(tmp_path, monkeypatch, [1, 2])
    assert finetune.dataset(Live({1, 2})) == [("/x/1.png", "a cat"), ("/x/2.png", "a cat")]


def test_a_stale_or_missing_cache_says_to_rebuild(tmp_path, monkeypatch):
    cache(tmp_path, monkeypatch, [1, 2])
    with pytest.raises(SystemExit, match="1 of 2 pairs.*--build"):
        finetune.dataset(Live({1}))
    finetune.CACHE.unlink()
    with pytest.raises(SystemExit, match="--build"):
        finetune.dataset(Live({1}))

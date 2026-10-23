import json

import numpy as np
import pytest

pytest.importorskip("iris3b")
from probes import iris_kd_cache as kc  # noqa: E402


def test_chunks_round_trip_and_draws_are_seeded(tmp_path):
    a = np.random.default_rng(0).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    b = np.random.default_rng(1).integers(0, 256, (3, 4, 3), dtype=np.uint8)
    np.save(tmp_path / "c00000.npy", np.concatenate([a.ravel(), b.ravel()]))
    (tmp_path / "c00000.json").write_text(json.dumps([[11, 0, 0.7, 0, 5, 7], [12, 0, 0.9, a.size, 3, 4]]))
    np.save(tmp_path / "c00001.npy", np.zeros(1, np.uint8))  # a chunk with no json is unfinished and unread
    meta, flat = kc.load(str(tmp_path))
    assert set(meta) == {(11, 0), (12, 0)}
    assert np.allclose(kc.target(meta, flat, 12, 0), b / 127.5 - 1)
    assert kc.t_of(11, 0) == kc.t_of(11, 0) and kc.T_LO <= kc.t_of(11, 1) < kc.T_HI

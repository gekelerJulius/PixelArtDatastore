import json

import numpy as np

from probes import ddo_diag


def test_sample_set_pairs_each_sample_with_its_prompt_and_drops_oversize(tmp_path):
    json.dump([["a cat", 8, 8], ["a dog", 8, 8]], open(tmp_path / "prompts.json", "w"))
    snap = np.empty(3, object)
    snap[:] = [np.zeros((8, 8, 3), np.uint8), np.ones((8, 8, 3), np.uint8), np.zeros((4000, 4000, 3), np.uint8)]
    np.savez(tmp_path / "samples.npz", snap=snap, jobs=np.array([[1, 0], [0, 0], [1, 1]]))
    s = ddo_diag.sample_set(str(tmp_path), 10)
    assert [c for c, _ in s] == ["a dog", "a cat"] and s[0][1].max() == 0

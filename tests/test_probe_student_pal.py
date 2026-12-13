import json

import numpy as np

from probes import student_pal


def test_finish_keeps_to_the_prompt_budget(tmp_path):
    g = np.linspace(0, 255, 48)
    a = np.stack(np.broadcast_arrays(g[:, None], g[None], 128 + 0 * g[None]), -1).astype(np.uint8)  # 2,304 colours
    ims = np.empty(1, object)
    ims[:] = [a]
    np.savez(tmp_path / "samples.npz", student=ims, cfg="{}")
    (tmp_path / "p.json").write_text(json.dumps([["a sky, a palette of at most 8 colours.", 48, 48]]))
    student_pal.main(str(tmp_path), str(tmp_path / "out"), str(tmp_path / "p.json"))
    b = np.load(tmp_path / "out" / "samples.npz", allow_pickle=True)["pal"][0]
    assert b.shape == a.shape and len(np.unique(b.reshape(-1, 3), axis=0)) <= 8

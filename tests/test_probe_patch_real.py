import numpy as np

from probes import patch_real as pr


def test_seam_follows_the_cheap_column():
    e = np.ones((6, 3))
    e[:, 1] = 0
    assert pr.seam(e).tolist() == [1] * 6


def test_quilt_rebuilds_an_image_whose_every_window_is_in_the_bank():
    import faiss
    rng = np.random.default_rng(0)
    pal = rng.integers(0, 256, (5, 3), dtype=np.uint8)
    a = pal[rng.integers(0, 5, (30, 26))]
    w = np.stack([a[y:y + 8, x:x + 8].reshape(-1) for y in range(23) for x in range(19)])
    idx = faiss.IndexFlatL2(192)
    idx.add(pr.lab(w.reshape(-1, 3)).reshape(len(w), -1))
    assert (pr.quilt(a, idx, w)[0] == a).all()

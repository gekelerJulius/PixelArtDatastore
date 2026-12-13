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


def test_quilt_fills_only_the_hole_it_is_given():
    """FINE's second pass: a 4x4 quilt into a hole in placed pixels rebuilds the hole and keeps the rest."""
    import faiss
    rng = np.random.default_rng(1)
    pal = rng.integers(0, 256, (5, 3), dtype=np.uint8)
    a = pal[rng.integers(0, 5, (20, 20))]
    w = np.stack([a[y:y + 4, x:x + 4].reshape(-1) for y in range(17) for x in range(17)])
    idx = faiss.IndexFlatL2(48)
    idx.add(pr.lab(w.reshape(-1, 3)).reshape(len(w), -1))
    done = np.ones((20, 20), bool)
    done[8:12, 8:12] = False
    out = a.copy()
    out[8:12, 8:12] = 0
    ol = pr.lab(out.reshape(-1, 3)).reshape(out.shape)
    assert (pr.quilt(a, idx, w, P=4, stride=3, init=(out, ol, done))[0] == a).all()

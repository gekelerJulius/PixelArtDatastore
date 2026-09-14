import numpy as np

from probes import multitask as mt


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, 16)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    rows = {t: np.arange(0) for t in mt.TASKS}
    ys = {t: np.array([]) for t in mt.TASKS}
    rows["pixel"] = np.arange(n)
    ys["pixel"] = (V[:, 0] > 0).astype(float)
    rows["outline"] = np.arange(n // 2)
    ys["outline"] = np.where(V[: n // 2, 1] > 0, "outlined", "no outline")
    return {"ids": np.arange(n), "V": V, "Z": V * 4, "uni": np.zeros(n, bool),
            "shape": np.array([f"s{i // 2}" for i in range(n)]),
            "variant": np.array([f"v{i}" for i in range(n)]), "rows": rows, "y": ys}


def test_exclude_takes_families_and_near_copies(monkeypatch):
    monkeypatch.setenv("PAD_DEVICE", "cpu")
    d = toy()
    d["V"][5] = d["V"][100]                       # a near-copy in another family
    out = mt.exclude(d, np.array([100]))
    assert out[100] and out[101] and out[5]       # itself, its shape family, its copy
    assert out.sum() == 3


def test_masked_mlp_learns_each_task_on_its_own_rows(monkeypatch):
    monkeypatch.setenv("PAD_DEVICE", "cpu")
    monkeypatch.setattr(mt, "TASKS", ("pixel", "outline"))
    d = toy()
    te = np.arange(0, 600, 5)
    ok = ~np.isin(np.arange(600), te)
    own = np.flatnonzero(ok)
    (p,) = mt.mlp(d, "pixel", [(own, ok, te)], steps=300, hidden=32)
    assert np.mean((p > 0.5) == (d["y"]["pixel"][te] == 1)) > 0.9
    te2 = te[te < 300]
    (q,) = mt.mlp(d, "outline", [(own[own < 300], ok, te2)], steps=300, hidden=32)
    assert np.mean(q == d["y"]["outline"][te2]) > 0.9

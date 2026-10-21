import numpy as np


def blocks(rng, n):
    """Four-colour 8 px blocks: drawn alike, so a fair critic cannot split two draws."""
    out = []
    for _ in range(n):
        pal = rng.integers(0, 256, (4, 3))
        out.append(pal[rng.integers(0, 4, (5, 5))].repeat(8, 0).repeat(8, 1).astype(np.uint8))
    return out


def test_auc_separates_noise_from_blocks_and_not_blocks_from_blocks(monkeypatch):
    import probes.c2st as c
    monkeypatch.setattr(c, "EPOCHS", 3)
    monkeypatch.setattr(c, "PER", 2)
    monkeypatch.setattr(c, "FOLDS", 2)
    rng = np.random.default_rng(0)
    b = blocks(rng, 40)
    noise = [rng.integers(0, 256, (40, 40, 3)).astype(np.uint8) for _ in range(40)]
    assert c.auc(noise, b)[0] > 0.95
    assert c.auc(b[:20], b[20:])[0] < 0.8


def test_flat_crops_are_not_evidence():
    import probes.c2st as c
    a = np.zeros((64, 64, 3), np.uint8)
    a[:, 40:] = np.random.default_rng(0).integers(0, 256, (64, 24, 3))  # flat left, busy right
    X, _ = c.crops([a], np.random.default_rng(0))
    assert len(X) and all(len(np.unique(x.reshape(-1, 3), axis=0)) >= c.MINCOL for x in X)

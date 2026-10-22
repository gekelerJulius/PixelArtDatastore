import numpy as np

from probes import iris_caption as ic


def test_style_edge_share_and_detail_tag():
    flat = np.zeros((8, 8, 3), np.uint8)
    check = (np.indices((8, 8)).sum(0) % 2 * 255).astype(np.uint8)[..., None].repeat(3, -1)
    assert ic.style(flat)[3] == 0.0 and ic.style(check)[3] == 1.0
    cuts, ecuts = (0.1, 0.5), (0.2, 0.4)
    assert "dense intricate detail" in ic.tag(ic.style(check), cuts, ecuts)
    assert "imple sparse detail" in ic.tag(ic.style(flat), cuts, ecuts)
    assert "detail" not in ic.tag((0.0, 4, 0.3, 0.3), cuts, ecuts)
    assert "detail" not in ic.tag((0.0, 4, 0.3), cuts, ecuts)  # a cached 3-tuple


def test_dino_head_fold_matches_the_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from probes.dino_head import fold
    rng = np.random.default_rng(0)
    X = rng.normal(3, 2, (60, 5))
    lab = (X[:, 0] + rng.normal(0, 1, 60) > 3).astype(int)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.1).fit(sc.transform(X), lab)
    w, b = fold(sc, lr)
    assert np.allclose(X @ w + b, lr.decision_function(sc.transform(X)))

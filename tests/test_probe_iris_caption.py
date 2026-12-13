import os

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


def test_scene_settings_keep_the_token_cap_and_whole_patches():
    """IRIS_K moves the art-pixel cap with the token cap, and a scene decode crops to whole patches at any K."""
    import subprocess
    import sys
    code = "from probes import iris_caption as ic; print(ic.K, ic.A, ic.AREA, ic.CROP, ic.DATA)"
    run = lambda **e: subprocess.run([sys.executable, "-c", code], env={**os.environ, **e}, capture_output=True,
                                     text=True, check=True).stdout.split()
    assert run() == ["4", "4", "28672", "4", "scratchpad/iris_caption/data.pkl"]  # W's set, unchanged
    for k, a, area in (("2", "8", "114688"), ("1", "16", "458752")):
        assert run(IRIS_K=k, MAX_SIDE="512", MIN_SIDE="128") == [k, a, area, "16", "scratchpad/iris_caption/data_128_512_4.pkl"]


def test_orphan_excess_pulls_only_the_excess_toward_a_neighbour():
    import torch
    flat = torch.zeros(1, 3, 8, 8)
    assert ic.orphan_excess(flat, flat, flat) is None
    raw = flat.clone()
    raw[0, :, 3, 3] = 0.9
    raw.requires_grad_(True)
    term = ic.orphan_excess(raw, raw.detach(), flat)
    term.backward()
    assert term > 0 and raw.grad[0, :, 3, 3].min() > 0  # descent lowers the orphan toward its neighbours' 0
    assert ic.orphan_excess(raw.detach(), raw.detach(), raw.detach()) is None  # the real's own orphan is free


def test_orphan_excess_leaves_a_checkerboard_dither_alone():
    import torch
    flat = torch.zeros(1, 3, 8, 8)
    board = flat.clone()
    board[0] = ((torch.arange(8)[:, None] + torch.arange(8)) % 2).float()  # every inner pixel an orphan
    assert ic.orphan_excess(board, board, flat) is None


def test_near_excess_merges_near_shades_and_spares_the_reals_share():
    """A flat filled with two shades 0.02 apart in a checker: excess near pairs; one step on the term brings them
    closer. A fake whose near pairs are no more than its real's is free."""
    import torch

    from probes.iris_caption import near_excess
    real = torch.full((1, 3, 8, 8), 0.2)
    raw = real.clone()
    raw[..., ::2, ::2] += 0.03
    raw[..., 1::2, 1::2] += 0.03
    raw.requires_grad_(True)
    term = near_excess(raw, raw.detach(), real)
    assert term is not None
    term.backward()
    after = (raw - 0.05 * raw.grad).detach()
    assert near_excess(after, after, real) < float(term)
    assert near_excess(real, real, real) is None


def test_compose_keeps_title_first_style_last_and_some_content():
    import numpy as np

    from probes.iris_caption import compose
    p = {"title": "A cat.", "view": "Side view.", "desc": "A cat sits.", "tags": "It shows cat.",
         "author": 'Title: "kitty"', "style": "Crisp."}
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = compose(p, rng).split("\n\n")
        assert c[-1] == "Crisp." and "A cat." not in c[1:]
        assert set(c) & {"A cat.", "A cat sits.", "It shows cat.", 'Title: "kitty"'}
    only = dict(p, title=None, desc=None, tags=None, author="Title: \"x\"")
    assert compose(only, rng).startswith('Title: "x"')

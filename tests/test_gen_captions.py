import types

import numpy as np

from pad.gen.captions import Captions, compose

P = {"title": "A cat.", "view": "Side view.", "desc": "A cat sits.", "tags": "It shows cat.",
     "author": 'Title: "kitty"', "style": "Crisp."}


def test_compose_keeps_title_first_style_last_and_some_content():
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = compose(P, rng).split("\n\n")
        assert c[-1] == "Crisp." and "A cat." not in c[1:]
        assert set(c) & {"A cat.", "A cat sits.", "It shows cat.", 'Title: "kitty"'}
    only = dict(P, title=None, desc=None, tags=None, author='Title: "x"')
    assert compose(only, rng).startswith('Title: "x"')


def _captions(mode, extra, share=0.5):
    c = Captions.__new__(Captions)  # the store is not read: extra is what plans() / parts() would build
    c.t, c.extra = types.SimpleNamespace(captions=mode, plan_share=share), extra
    return c


def test_a_chunk_is_rebuilt_the_same_from_its_position():
    rows = [(i, None, f"Title {i}.\n\nView.\n\nCrisp.") for i in range(40)]
    parts = _captions("parts", {i: dict(P, title=f"Title {i}.") for i in range(40)})
    assert parts.chunk(rows, 7) == parts.chunk(rows, 7) != parts.chunk(rows, 8)
    plan = _captions("plan", {i: f"Plan {i}." for i in range(0, 40, 2)})
    got = plan.chunk(rows, 7)
    assert got == plan.chunk(rows, 7)
    assert all(g == r[2] for g, r in zip(got[1::2], rows[1::2]))  # no plan, no change
    kept = [g for g in got[::2] if "Plan" in g]
    assert 0 < len(kept) < 20 and all(g.split("\n\n")[1].startswith("Plan") for g in kept)

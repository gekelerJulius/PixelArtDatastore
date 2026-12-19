import numpy as np

from pad import nouns


def test_text_is_the_subject_then_the_surprising_nouns(monkeypatch):
    # 3 nouns on a 2-d vector: "shirt" has the highest raw logit everywhere
    # (the base rate), so only the z-ranking puts the surprising noun first
    h = {"vocab": np.array(["shirt", "mouse", "hat"]),
         "W": np.array([[0, 1, 0], [0, 0, 1]], np.float32), "b": np.array([5, 0, 0], np.float32),
         "mean": np.array([5, 0, 0], np.float32), "std": np.ones(3, np.float32),
         "SW": np.array([[0, 0, 1], [0, 1, 0]], np.float32), "Sb": np.zeros(3, np.float32)}
    monkeypatch.setattr(nouns, "head", lambda: h)
    got = nouns.text(np.array([[1, 0], [0, 1]], np.float32))
    # the subject head's noun leads and is not repeated behind itself
    assert got == ["hat mouse shirt", "mouse hat shirt"]
    assert nouns.text(np.array([[1, 0]], np.float32), k=2) == ["hat mouse"]

"""`pad evals`'s yardstick: a stored column that moves is flagged, and the same
column measured twice is not."""
import numpy as np

from _store import add, scratch
from pad import evals, nouns


def test_a_shuffled_column_is_flagged_and_a_steady_one_is_not(tmp_path, monkeypatch):
    monkeypatch.setattr(nouns, "head", lambda: {"vocab": []})
    d = scratch()
    rng = np.random.default_rng(0)
    for i in range(200):
        y = i % 2 == 0
        add(d, tmp_path / f"{i}.png", human_medium="pixel art" if y else "not pixel art",
            pix_conf=float(np.clip(0.7 * y + rng.normal(0.15, 0.15), 0, 1)))
    d.commit()
    first = {r[0][:2]: r for r in evals.run(d)}
    assert first[("medium", "auc")][0][2] > 0.9 and first[("medium", "auc")][1] is None
    assert not any(f for _, _, f in evals.run(d))     # same rows, same seed
    # a head scored on the wrong vectors: the right predictions on the wrong rows
    ids, p = zip(*d.execute("SELECT id, pix_conf FROM images").fetchall())
    for i, v in zip(ids, rng.permutation(p)):
        d.execute("UPDATE images SET pix_conf = ? WHERE id = ?", (float(v), i))
    d.commit()
    assert {r[0][:2]: r[2] for r in evals.run(d)}[("medium", "auc")]

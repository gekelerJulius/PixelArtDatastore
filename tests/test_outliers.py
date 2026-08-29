"""Outlier scoring: the planted oddity must come out on top, and an ordinary
image must not be dragged up with it."""
import numpy as np
from PIL import Image

from pad import db as dbmod
from pad.outliers import COLS, MILD, Z_MAX, measure, scores


def corpus(d, n=60, odd_at=7):
    """`n` ordinary 32x32 sprites and one 900x9 near-black banner."""
    rng = np.random.default_rng(0)
    for i in range(n):
        odd = i == odd_at
        d.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale,"
            " n_colors, palette, has_alpha, alpha_ratio, format, bytes, phash, dhash)"
            " VALUES (?,?,'x',0,?,?,1,?,'[]',0,0.0,'PNG',?,0,0)",
            (i, f"/{i}", 900 if odd else 32, 9 if odd else 32,
             2 if odd else 20 + i % 5, 90 if odd else 2000))
        d.execute(
            f"INSERT INTO stats (image_id, {','.join(COLS)}) VALUES (?{',?' * len(COLS)})",
            [i] + [0.01 if odd else 0.5 + rng.normal(0, 0.01) for _ in COLS])
    d.commit()


def test_the_planted_oddity_ranks_first():
    d = dbmod.connect(":memory:")
    corpus(d)
    ids, score, z, names, _ = scores(d)

    assert ids[score.argmax()] == 7, sorted(zip(score, ids))[-3:]
    row = z[list(ids).index(7)]
    hot = [names[j] for j in np.argsort(-np.abs(row)) if abs(row[j]) >= MILD]
    assert {"aspect", "area", "dom_share"} <= set(hot), hot
    assert score.max() > MILD and (np.abs(z) <= Z_MAX).all()
    # and nothing ordinary comes close: a scale estimate that is too small is
    # what manufactures false outliers, which is what _robust guards against.
    assert (score[ids != 7] < score.max() / 2).all()


def test_measure_reads_what_it_says_it_reads(tmp):
    """Half red, half black: the statistics are known exactly."""
    a = np.zeros((16, 16, 4), np.uint8)
    a[..., 3] = 255
    a[:8] = [255, 0, 0, 255]
    p = tmp / "half.png"
    Image.fromarray(a).save(p)

    m = measure(p)
    assert abs(m["dom_share"] - 0.5) < 1e-6, m       # two colours, equal shares
    assert abs(m["entropy"] - 1.0) < 1e-6, m         # ...so exactly one bit
    assert m["edge_density"] > 0 and m["hue_conc"] > 0.9, m

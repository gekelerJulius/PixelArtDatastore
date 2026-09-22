"""Outlier scoring: the planted oddity must come out on top, and an ordinary
image must not be dragged up with it."""

from _store import scratch
import numpy as np
from PIL import Image

from pad import db as dbmod
from pad.outliers import COLS, MILD, Z_MAX, measure, scores


def corpus_rows(d, n=60, odd_at=7):
    """`n` ordinary 32x32 sprites and one 900x9 near-black banner."""
    rng = np.random.default_rng(0)
    for i in range(n):
        odd = i == odd_at
        d.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height, pixel_scale, n_colors, has_alpha, alpha_ratio, format, bytes, phash, dhash) VALUES (?, ?, 'x', now(), ?, ?, 1, ?, false, 0.0, 'PNG', ?, 0, 0)",
            (i, f"/{i}", 900 if odd else 32, 9 if odd else 32,
             2 if odd else 20 + i % 5, 90 if odd else 2000))
        d.execute(
            f"INSERT INTO image_stats (image_id, {','.join(COLS)}) VALUES (?{',?' * len(COLS)})",
            [i] + [0.01 if odd else 0.5 + rng.normal(0, 0.01) for _ in COLS])
    d.commit()


def test_the_planted_oddity_ranks_first():
    d = scratch()
    corpus_rows(d)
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


def test_noise_separates_a_grain_overlay_from_a_busy_drawing(tmp):
    """The axis has to fire on noise and stay silent on ordinary complexity.

    `n_colors` and `entropy` cannot tell these two apart - both go up - which
    is why images like 639583 sat in the outlier list with no axis naming the
    reason. A 600x600 canvas so the nine sampling windows do not all overlap.
    """
    rng = np.random.default_rng(1)
    art = np.zeros((600, 600, 4), np.uint8)
    art[..., 3] = 255
    # a busy drawing: many flat blocks, many colours, hard edges everywhere
    for _ in range(400):
        y, x = rng.integers(0, 580, 2)
        art[y:y + 20, x:x + 20, :3] = rng.integers(0, 256, 3)

    clean = tmp / "clean.png"
    Image.fromarray(art).save(clean)
    grainy = art.astype(np.int16)
    grainy[..., :3] += rng.integers(-25, 26, (600, 600, 3))
    noisy = tmp / "noisy.png"
    Image.fromarray(np.clip(grainy, 0, 255).astype(np.uint8)).save(noisy)

    flat, over = measure(clean), measure(noisy)
    assert flat["noise"] == 0, flat["noise"]
    # 5 here against a corpus p99 of 1; the real overlays read 8 to 18.
    assert over["noise"] >= 4, over["noise"]
    # ...and the axis that used to carry these images cannot: entropy is high
    # for the clean drawing too, and only higher for the overlay. Ordering the
    # outlier list by it puts a painting and a grain overlay in the same place.
    assert over["entropy"] > flat["entropy"] > 3, (flat["entropy"], over["entropy"])


def test_one_row_scored_against_a_sample_matches_scoring_the_whole_corpus():
    """What `/i/<id>`'s outlier panel does now (browse_views.outlier_panel).

    The panel used to index a corpus-wide matrix - 66.2s on the first detail
    page of every process (docs/measured/bookkeeping.md § 14dz). Scoring one row
    against medians taken elsewhere is only the same answer if `ref` really is
    the whole of what the corpus contributes, so that is what is asserted here
    rather than that it is fast.
    """
    from pad.outliers import corpus, matrix

    d = scratch()
    corpus_rows(d)
    ref, med, names = corpus(d)
    whole_ids, _, whole_z, _, _ = scores(d)
    one_ids, _, one_z, one_names, _ = scores(d, "i.id = 7", ref)

    assert list(one_ids) == [7] and one_names == names
    assert np.allclose(one_z[0], whole_z[list(whole_ids).index(7)])
    # and `mat` is the same read, not a second one: corpus() and scores() over
    # one prebuilt matrix are what `browse_util._sample` feeds both of.
    mat = matrix(d, "true")
    assert np.allclose(corpus(None, mat=mat)[1], med, equal_nan=True)
    assert np.allclose(scores(None, ref=ref, mat=mat)[2], whole_z)

import numpy as np


def _rgba(rgb):
    return np.dstack([rgb, np.full(rgb.shape[:2], 255)]).astype(np.uint8)


def test_dither_grid_finds_an_offset_dithered_grid_and_not_one_on_noise():
    # 6VCR's GIFs: a 4x drawing with near-colour dither, which clean's tol-8
    # FLAT_Q test misses; it must come back at k = 4 and its offset
    from pad.clean import dither_grid
    rng = np.random.default_rng(0)
    art = rng.integers(0, 256, (40, 40, 3)).repeat(4, 0).repeat(4, 1)
    jitter = np.where(rng.random(art.shape[:2])[..., None] < 0.15, rng.integers(-6, 7, art.shape), 0)
    a = _rgba(np.clip(art + jitter, 0, 255))[1:, 3:]
    assert dither_grid(a)[:3] == (4, 3, 1)
    assert dither_grid(_rgba(rng.integers(0, 256, (160, 160, 3))))[0] == 1


def test_dither_grid_does_not_rescue_fine_detail_on_a_flat_canvas():
    # the near-mode test alone passed this at k = 16: 97% of the pixels are
    # the canvas. The strong changes of a 1 px drawing sit on every phase.
    from pad.clean import dither_grid
    rng = np.random.default_rng(1)
    a = np.full((256, 256, 3), 40)
    a[120:136, 120:136] = rng.integers(0, 256, (16, 16, 3))
    assert dither_grid(_rgba(a))[0] == 1


def test_restore_cleans_a_dithered_gif_as_lossy(tmp_path):
    from PIL import Image

    from pad import clean
    rng = np.random.default_rng(2)
    pal = rng.integers(0, 256, (6, 3))
    art = pal[rng.integers(0, 6, (40, 40))].repeat(4, 0).repeat(4, 1)
    a = np.clip(art + rng.integers(-6, 7, art.shape), 0, 255).astype(np.uint8)
    p = tmp_path / "d.gif"
    Image.fromarray(a).quantize(256, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE).save(p)
    info = clean.restore(p)[1]
    assert info["scale"] == 4 and info["was_lossy"] and info["native_w"] == 40
    assert info["true_colors"] <= 8

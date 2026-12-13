import numpy as np
from PIL import Image

from probes.pixels_dino import MEAN, STD, fixed


def test_fixed_crops_large_and_upscales_small_without_blending(tmp_path):
    big = np.zeros((500, 400, 3), np.uint8)
    big[250, 200] = 255                              # the centre pixel survives a crop
    Image.fromarray(big).save(tmp_path / "big.png")
    x, cropped = fixed(tmp_path / "big.png")
    assert cropped and x.shape == (384, 384, 3)
    white = (1 - MEAN) / STD
    assert np.allclose(x[250 - 58, 200 - 8], white)  # crop offset (500-384)//2, pad (384-384)//2... width fits
    assert np.isclose(x, white).all(-1).sum() == 1   # not resampled into neighbours

    small = np.zeros((10, 16, 3), np.uint8)
    small[0, 0] = 255
    Image.fromarray(small).save(tmp_path / "small.png")
    x, cropped = fixed(tmp_path / "small.png")
    assert not cropped
    k = 384 // 16                                    # 24: the largest integer that fits
    hits = np.isclose(x, white).all(-1)
    assert hits.sum() == k * k                       # one pixel became a k x k block, nothing more
    assert np.abs(x[:10]).max() < 0.01              # padded above with the mean, which is ~0

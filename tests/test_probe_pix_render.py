import numpy as np
import torch

from probes import pix_render as pr


def test_render_fills_every_pixel_from_the_palette_and_trains():
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 4, (64, 64, 1)).repeat(3, -1).astype(np.uint8) * 60 for _ in range(4)]
    soft, pal, idx, clean = pr.batch(imgs, rng, n=2)
    assert soft.shape == (2, 3, 64, 64) and pal.shape == (2, pr.NCOL, 3) and idx.max() < pr.NCOL
    m = pr.net()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    first = None
    for _ in range(15):
        loss = pr.masked_loss(m, soft, pal, idx, clean, rng)
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first
    out = pr.render(m.eval(), soft[:, :, :20, :24], pal, rounds=3)
    assert out.shape == (2, 20, 24) and out.min() >= 0 and out.max() < pr.NCOL


def test_pairs_crop_soft_and_pixels_together():
    from probes.iris_palsample import oklab
    rng = np.random.default_rng(1)
    a = rng.integers(0, 4, (80, 96, 1)).repeat(3, -1).astype(np.uint8) * 60
    s = oklab(torch.from_numpy(a).float() / 127.5 - 1).half().numpy()  # a "soft" that is the image itself
    soft, _, _, clean = pr.batch([(a, s)], rng, n=3)
    assert (soft - clean).abs().max() < 0.01  # same window, same rotation and flip

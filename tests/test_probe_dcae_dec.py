import numpy as np
import torch

from probes import dcae_dec as dd


class _V:
    """DC-AE's shape contract: 32x down to 32 channels."""
    def encode(self, x):
        return type("E", (), {"latent": torch.nn.functional.avg_pool2d(x, 32).repeat(1, 11, 1, 1)[:, :32]})()


def test_crop_targets_sit_under_their_latents():
    rng = np.random.default_rng(0)
    rs = [(0, rng.integers(0, 255, (40, 60, 3)).astype(np.uint8), ""), (1, rng.integers(0, 255, (100, 30, 3)).astype(np.uint8), "")]
    z, x = dd.crops(_V(), rs, [0, 1], 512, rng, "cpu")
    assert x.shape[-1] == z.shape[-1] * 32 and x.shape[-2] == z.shape[-2] * 32
    assert torch.allclose(_V().encode(x).latent, z, atol=1e-5)  # each target is the window its latents encode

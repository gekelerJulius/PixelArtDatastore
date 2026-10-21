import torch

from probes.iris_lora import dlogistic


def test_dlogistic_is_a_distribution_whose_mode_is_the_rounded_centre():
    torch.manual_seed(0)
    mu = torch.rand(4096) * 2.2 - 1.1  # past both ends too: the end bins take the tails
    for s in (0.002, 0.02, 0.3):
        lp = dlogistic(mu, torch.full_like(mu, s).log())
        assert torch.allclose(lp.logsumexp(-1), torch.zeros(4096), atol=1e-4)
        if s < 1 / 255:  # wider than a bin, an end bin's tail can outweigh its neighbour
            level = (mu.clamp(-1, 1) + 1) * 127.5
            # on a bin edge the end bins' tails tip a near-tie, which is the likelihood being right
            clear = ((level - level.floor() - 0.5).abs() * 2 / 255 > 2 * s) | (mu.abs() > 1)
            assert (lp.argmax(-1) == level.round().long())[clear].all()


def test_partition_ignores_exact_values_and_counts_wrong_groups():
    import numpy as np

    from probes.iris_lora import partition
    rng = np.random.default_rng(0)
    pal = rng.integers(0, 256, (6, 3), dtype=np.uint8)
    idx = rng.integers(0, 6, (32, 32))
    truth = pal[idx]
    shifted = (pal.astype(int) + 2).clip(0, 255).astype(np.uint8)[idx]  # every colour two levels off
    assert partition(truth, shifted) == 1.0
    wrong = shifted.copy()
    wrong[:8] = shifted[0, 0]  # a quarter of the rows painted one colour
    assert partition(truth, wrong) < 0.9


def test_partition_takes_a_truth_with_more_colours_than_a_palette_holds():
    import numpy as np

    from probes.iris_lora import partition
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)  # ~4,096 colours
    assert 0 < partition(truth, truth) <= 256 / truth[..., 0].size + 1e-9


def test_partition_reads_a_slightly_noisy_truth_as_nearly_right():
    # median-cut straight to the count scored truth + sigma 1 at 0.47; a metric
    # that calls imperceptible noise half wrong is measuring the noise
    import numpy as np

    from probes.iris_lora import partition
    rng = np.random.default_rng(0)
    pal = rng.integers(0, 256, (12, 3))
    idx = np.zeros((64, 64), int)
    idx[8:56, 8:56] = rng.integers(1, 12, (48, 48))
    truth = pal[idx].astype(np.uint8)
    noisy = np.clip(truth + rng.normal(0, 2, truth.shape), 0, 255).round().astype(np.uint8)
    assert partition(truth, noisy) > 0.95

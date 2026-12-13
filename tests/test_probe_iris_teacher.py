import numpy as np
import pytest

torch = pytest.importorskip("torch")
iris3b = pytest.importorskip("iris3b")
from probes import iris_teacher as it  # noqa: E402


def test_bridge_keeps_snr_and_unit_noise():
    for t in (0.1, 0.5, 0.9):
        td = it.t_display(t, 2)
        assert td / (1 - td) == pytest.approx(2 * t / (1 - t))
    ed, en = it.noise(0, 0, 64, 64, 2, device="cpu")
    assert ed.shape[-1] == 128 and en.shape[-1] == 64
    assert en.std().item() == pytest.approx(1.0, abs=0.03)
    assert torch.equal(it.noise(0, 0, 64, 64, 2, device="cpu")[1], en)  # the student re-reads the same draw


def test_posterior_var_limits():
    rgb = np.random.default_rng(0).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    x = rgb.astype(np.float32) / 127.5 - 1
    assert it.posterior_var(rgb, 1e-4) < 1e-6
    assert it.posterior_var(rgb, 1 - 1e-4) == pytest.approx(float((x ** 2).mean()), rel=1e-3)
    assert it.posterior_var(rgb, 0.3) < it.posterior_var(rgb, 0.7)


def test_weight_goes_to_zero_where_student_beats_teacher():
    bias = {"0.3": {"L_T": 0.02, "w": 0.4}, "0.9": {"L_T": 0.2, "w": 0.95}}
    assert it.weight(bias, {0.3: 0.01, 0.9: 0.3}) == {0.3: 0.0, 0.9: 0.95}


def test_tweedie_recovers_the_gaussian_posterior_variance():
    s2, t = 0.3, 0.6
    gain = (1 - t) * s2 / ((1 - t) ** 2 * s2 + t * t)  # E[x0 | x_t] for x0 ~ N(0, s2), x_t = (1-t) x0 + t eps
    z = torch.randn(1, 3, 32, 32)
    r = torch.randint(0, 2, z.shape).float() * 2 - 1
    assert it.tweedie(lambda x: gain * x, z, t, r, r, 0.05) == pytest.approx(s2 * t * t / ((1 - t) ** 2 * s2 + t * t))

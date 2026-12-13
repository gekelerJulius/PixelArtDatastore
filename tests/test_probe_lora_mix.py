import torch

from probes.lora_mix import mix


def test_mix_is_linear_in_the_update():
    g = torch.Generator().manual_seed(0)
    one = lambda: {"m.lora_A.default.weight": torch.randn(4, 8, generator=g), "m.lora_B.default.weight": torch.randn(6, 4, generator=g)}
    a, b = one(), one()
    m = mix(a, b, 0.3)
    d = lambda s: s["m.lora_B.default.weight"] @ s["m.lora_A.default.weight"]
    assert torch.allclose(d(m), 0.3 * d(a) + 0.7 * d(b), atol=1e-5)

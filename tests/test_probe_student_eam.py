import copy

import torch
from peft import LoraConfig, inject_adapter_in_model

from pad.gen import config
from probes import student_eam


def _net():
    class Block(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.qkv, s.proj = torch.nn.Linear(8, 24), torch.nn.Linear(8, 8)
            s.mlp = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8))

        def forward(s, x):
            return s.mlp(s.proj(s.qkv(x)[:, :8]))

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.blocks, s.out = torch.nn.ModuleList([Block(), Block()]), torch.nn.Linear(8, 8)

        def forward(s, x):
            for b in s.blocks:
                x = b(x)
            return s.out(x)
    return Net


def test_merged_net_is_the_adapted_net_and_adapter_off_is_the_base():
    torch.manual_seed(0)
    Net = _net()
    base = Net()
    x = torch.randn(4, 8)
    want0 = base(x)
    net = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=student_eam.TARGET), copy.deepcopy(base))
    assert len(student_eam.lora_layers(net)) == 8  # every projection of both blocks, and not `out`
    assert torch.allclose(net(x), want0, atol=1e-6)  # B starts at zero: the policy starts as the base
    for n, p in net.named_parameters():
        if "lora_B" in n:
            p.data.normal_()
    adapted = net(x)
    assert not torch.allclose(adapted, want0, atol=1e-3)
    fresh = Net()
    fresh.load_state_dict(student_eam.merged(net))
    assert torch.allclose(fresh(x), adapted, atol=1e-5)
    for _, m in student_eam.lora_layers(net):
        m.enable_adapters(False)
    assert torch.allclose(net(x), want0, atol=1e-6)


def test_both_eam_recipes_load_and_iris_keeps_its_keys():
    e = config.load("pad/gen/recipes/eam.toml", config.Eam)
    st = config.load("pad/gen/recipes/eam_student.toml", config.EamStudent)
    a, b = config.as_dict(e), config.as_dict(st)
    assert "rank" not in a and "warmup" not in a  # a running Iris checkpoint's recipe diff stays empty
    assert set(b) - set(a) == {"rank", "warmup"}
    shared = ("lam", "c", "self_v", "n_t", "seeds", "samples", "chunk", "lr", "wd", "clip", "prompts", "text")
    assert {k: a[k] for k in shared} == {k: b[k] for k in shared}

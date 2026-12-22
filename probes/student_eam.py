"""EAM on the pixel student: pad/gen/eam_train.run, Iris's loop, with the student as the policy (todo/186).

On-policy KD from Iris failed structurally: an MSE onto the teacher's posterior-mean x0 blurred an 8-step student
(opkd1, the memory mse-kd-blurs-few-step). EAM's target is the student's own base velocity plus a reward step, so
there is no teacher mean to blur toward, and an x1 is ~0.2 s here against Iris's 10.5 s.

What differs from Iris is only what has to: the policy is a peft LoRA on the trunk's attention and MLP projections
(iris.TARGETS' counterpart), its base the same net with the adapter off (Iris swaps in its warm adapter, which is the
same thing for a run that starts from it). Its x1 are student_swap's draws, finished as student_swap finishes them,
because the reward head is fitted on exactly those. Its guidance is CFG on x, so the caption row's share of the
guided velocity is cfg, not Iris's style_cfg. Its velocity is (z - x) / max(t, T_MIN), the student's own v-loss.
Its canvas is padded to side(): the loss is masked to the picture, the padding is -1 as in training.

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python -m probes.student_eam pad/gen/recipes/eam_student.toml \\
        --out scratchpad/student_eam/NAME --hours H [--set eamstudent.lam=2]

Snapshots (OUT/s<h>h.pt) carry the merged net and draw with student_swap.py NAME=OUT/s1.0h.pt:raw."""
import argparse
import json
import os

import numpy as np

# every attention and MLP projection of the trunk, as iris.TARGETS is Iris's
TARGET = r"blocks\.\d+\.(qkv|proj|mlp\.0|mlp\.2)"


def lora_layers(net):
    from peft.tuners.lora import LoraLayer
    return [(n, m) for n, m in net.named_modules() if isinstance(m, LoraLayer)]


def merged(net):
    """-> the plain state dict with each adapter folded into its base weight, as build() names it."""
    sd = {k.replace(".base_layer", ""): v.detach().clone() for k, v in net.state_dict().items() if "lora_" not in k}
    for n, m in lora_layers(net):
        sd[f"{n}.weight"] += m.get_delta_weight("default").to(sd[f"{n}.weight"].dtype)
    return sd


class Student:
    def __init__(self, e):
        import copy

        import torch
        from peft import LoraConfig, inject_adapter_in_model

        from probes import student as s
        from probes import student_swap as sw
        assert s.TEXT == "tokens", "the unconditional branch below is TEXT=tokens' (generate's y2 / ym2)"
        self.e, self.sm = e, e.sampler
        net, self.meta = sw.load(e.warm, "cuda")
        assert not s.REG, "a REG net's token would need its own EAM state"
        net.requires_grad_(False)
        # rank 0 trains every weight against a frozen copy: the student is a 97M net trained whole at lr 2e-4, and a
        # rank-32 LoRA at 1e-4 had moved its weights 0.18% (median, |BA| / |W|) in 17 steps, a null bench (2026-11-08).
        # The optimizer's state then sits beside the reward's features, so those leave the card as Iris's do.
        self.tight = e.rank == 0
        if self.tight:
            self.base, self.net, self.layers = net, copy.deepcopy(net), []
            self.net.requires_grad_(True)
            self.names, self.params = map(list, zip(*self.net.named_parameters()))
        else:
            self.base = None
            self.net = inject_adapter_in_model(LoraConfig(r=e.rank, lora_alpha=e.rank, target_modules=TARGET), net)
            self.names = [n for n, p in self.net.named_parameters() if "lora_" in n]
            self.params = [p for n, p in self.net.named_parameters() if "lora_" in n]
            for p in self.params:
                p.requires_grad_(True)
            self.layers = [m for _, m in lora_layers(self.net)]
        with open(e.prompts) as fh:
            caps = [p[0] for p in json.load(fh)]
        self.tv, self.toff = s.text_cache(caps, sw.text_path(os.path.dirname(e.prompts)))
        print(f"student {self.meta}, {'every weight' if self.tight else f'LoRA rank {e.rank}'}: {sum(p.numel() for p in self.params) / 1e6:.2f}M", flush=True)

    def ready(self):
        self.net.eval()

    def chunk(self, idx, caps, opt):
        import torch
        out = []
        for p in idx:
            y = torch.from_numpy(np.asarray(self.tv[self.toff[p]:self.toff[p + 1]], np.float32))[None]
            y = y.to("cuda", torch.bfloat16)
            out.append((y, torch.ones(y.shape[:2], dtype=torch.bool, device="cuda")))
        return out

    def shift(self, nh, nw):
        from probes import student as s
        return s.shift_of(nh, nw)

    def draw(self, cond, cap, size, g, seed):
        import torch

        from probes import student as s
        from probes import student_swap as sw
        (y, ym), (nh, nw), b = cond, size, self.e.seeds
        hw = (s.side(nh), s.side(nw))
        ims = s.generate(self.net, [(hw, (nh, nw), y, ym)] * b, "cuda", steps=self.sm.steps, cfg=self.sm.cfg, seed=seed)
        ims = sw.finish(ims, [cap] * b, "cuda")
        x1 = torch.full((b, 3, *hw), -1.0, device="cuda")
        x1[..., :nh, :nw] = torch.from_numpy(np.stack([a[..., :3] for a in ims])).cuda().permute(0, 3, 1, 2) / 127.5 - 1
        m = torch.zeros((1, 1, *hw), device="cuda")
        m[..., :nh, :nw] = 1
        return x1, (nh, nw), m

    def velocities(self, xt, tt, cond, m):
        import torch

        from probes import student as s
        y, ym = cond
        n, cfg = len(tt), self.sm.cfg
        y, ym, m, off = y.expand(n, -1, -1), ym.expand(n, -1), m.expand(n, -1, -1, -1), torch.zeros_like(ym).expand(n, -1)
        vel = lambda x: (xt - x) / tt.clamp(min=s.T_MIN).view(-1, 1, 1, 1)  # noqa: E731
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                for layer in self.layers:
                    layer.enable_adapters(False)
                bc, bu = (self.net if self.base is None else self.base)(torch.cat([xt, xt]), torch.cat([m, m]), torch.cat([tt, tt]), torch.cat([y, y]),
                                  torch.cat([ym, off])).float().chunk(2)
                for layer in self.layers:
                    layer.enable_adapters(True)
                vu = vel(self.net(xt, m, tt, y, off).float())
            vc = vel(self.net(xt, m, tt, y, ym).float())
        return vel(bu + cfg * (bc - bu)), vu + cfg * (vc - vu), vc, cfg

    def snapshot(self, state):
        if not self.layers:  # every weight trained: the net is the snapshot, and last.pt already holds the params
            return {"net": {k: v.detach().clone() for k, v in self.net.state_dict().items()}, "ema": [], "state": state}
        return {"net": merged(self.net), "ema": [], "state": state,
                "lora": {n: p.detach().clone() for n, p in zip(self.names, self.params)}}


def main():
    import torch

    from pad.gen import config, eam_train
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    e = config.load(a.recipe, config.EamStudent, a.set)
    print(json.dumps(config.as_dict(e), indent=1), flush=True)
    torch.set_float32_matmul_precision("high")
    eam_train.run(e, a.out, a.hours, Student(e))


if __name__ == "__main__":
    main()

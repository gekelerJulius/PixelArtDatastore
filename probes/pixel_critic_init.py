"""Does DUO's pixel critic learn faster from a pretrained backbone? (owner, 2026-10-30: the scratch CNN sat at
0.52-0.57 accuracy for 200+ steps while fakes carried 10% orphan pixels against the reals' 6%.) Held-out AUC after
a fixed number of steps on the bench's deploy fakes against scene128's reals, 64 px native crops as DUO cuts them:
pixel_pick.deep() from scratch against ImageNet ResNet-18 fed the crop at 4x NEAREST, so its stride-4 stem lands
one feature per art pixel instead of averaging four of them away.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 BENCH=scratchpad/scene128 \
        .venv/bin/python probes/pixel_critic_init.py
"""
import json
import os
import pickle

import numpy as np

FAKES = os.environ.get("FAKES", "scratchpad/iris_palsample/s128_ddo_retr_c3s6")
BENCH = os.environ.get("BENCH", "scratchpad/scene128")
STEPS, B, CHECK, FOLDS = 300, 32, (50, 100, 300), 3
SCALE = int(os.environ.get("SCALE", "4"))    # NEAREST factor; the whole-image critic is 2 (todo/180, one-critic idea)
CROP = int(os.environ.get("CROP", "64"))     # native px a side
FREEZE = float(os.environ.get("FREEZE", "0"))  # share of a timm model's parameters (stem first) held at ImageNet
ONLY = int(os.environ.get("FOLD", "-1"))  # one fold for a quick shortlist


def models():
    import torch
    import torchvision

    from probes.pixel_pick import deep

    def res(pre):
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pre else None)
        m.fc = torch.nn.Linear(512, 1)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return lambda x: m(((x.repeat_interleave(4, 2).repeat_interleave(4, 3) + 1) / 2 - mean.to(x.device))
                           / std.to(x.device)), m
    def tm(name):
        import timm
        m = timm.create_model(name, pretrained=True, num_classes=1)
        c = m.pretrained_cfg
        mean, std = (torch.tensor(v)[:, None, None] for v in (c["mean"], c["std"]))
        if os.environ.get("FREEZE_BN"):  # as DUO runs it: ImageNet statistics, since its batches are one class each
            m.train = lambda mode=True: torch.nn.Module.train(m, mode) and [b.eval() for b in m.modules()
                                                                            if isinstance(b, torch.nn.BatchNorm2d)] and m
        for p in list(m.parameters())[:int(FREEZE * len(list(m.parameters())))]:
            p.requires_grad_(False)
        return lambda x: m(((x.repeat_interleave(SCALE, 2).repeat_interleave(SCALE, 3) + 1) / 2 - mean.to(x.device))
                           / std.to(x.device)), m
    if os.environ.get("TIMM"):  # comma list of timm names, each pretrained at 4x NEAREST
        return {n: (*tm(n), float(os.environ.get("TIMM_LR", "1e-4"))) for n in os.environ["TIMM"].split(",")}
    d = deep()
    return {"deep scratch": (d, d, 2e-4), "resnet18 scratch": (*res(False), 2e-4),
            "resnet18 imagenet": (*res(True), 1e-4)}


def main():
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score

    from pad import util
    from probes import c2st
    dev = util.device()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    c2st.CROP = CROP
    z = np.load(f"{FAKES}/samples.npz", allow_pickle=True)
    fake = list(z[next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))])
    keep = set(json.load(open(f"{BENCH}/real_ids.json")))
    reals = [r[1][..., :3] for r in pickle.load(open(f"{BENCH}/data.pkl", "rb")) if r[0] in keep]
    rng = np.random.default_rng(0)
    Xf, of = c2st.crops([a[..., :3] for a in fake], rng)
    Xr, orr = c2st.crops(reals, rng)
    X = torch.from_numpy(np.concatenate([Xf, Xr])).permute(0, 3, 1, 2).contiguous()
    y = torch.cat([torch.ones(len(Xf)), torch.zeros(len(Xr))])
    owner = np.r_[of, orr + 10_000]
    fold = owner % FOLDS
    print(f"{len(Xf)} fake / {len(Xr)} real 64 px crops", flush=True)
    for name in models():
        aucs = {c: [] for c in CHECK}
        for k in ([ONLY] if ONLY >= 0 else range(FOLDS)):
            torch.manual_seed(k)
            f, m, lr = models()[name]
            m.to(dev)
            opt = torch.optim.Adam([q for q in m.parameters() if q.requires_grad], lr, betas=(0.5, 0.999))
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            g = np.random.default_rng(k)
            for s in range(1, STEPS + 1):
                m.train()
                idx = torch.from_numpy(g.choice(tr, B))
                # fp32 on the card too: fold 0 of the ConvNeXt runs was fp32 on the CPU, and BCE refuses autocast
                loss = F.binary_cross_entropy_with_logits(f(X[idx].to(dev))[:, 0], y[idx].to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if s in CHECK:
                    m.eval()
                    with torch.no_grad():
                        sc = torch.cat([f(X[torch.from_numpy(c)].to(dev))[:, 0] for c in np.array_split(te, 16)]).cpu().numpy()
                    aucs[s].append(roc_auc_score(y[te].numpy(), sc))
            print(f"  {name} fold {k}: " + "  ".join(f"{c}:{aucs[c][-1]:.3f}" for c in CHECK), flush=True)
        print(f"{name:20s} held-out AUC " + "  ".join(f"@{c} {np.mean(v):.3f}" for c, v in aucs.items()), flush=True)


if __name__ == "__main__":
    main()

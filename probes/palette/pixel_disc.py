# The goal's pixel discriminator on exit 2's dumps (08-the-head-s-view.md): a plain CNN sees whole 64 px windows
# (Oklab + inside flag) and tells reals from own draws; held-out window AUC per epoch. Where the causal critic of
# pixel_critic.py reads chance, this says whether pixels still carry a tell the critic's form cannot use.
#   ./gpu-job.sh disc env -u PYTHONPATH .venv/bin/python probes/palette/pixel_disc.py scratchpad/s64r9D3 66400 [epochs]
import os, sys, time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from pixel_critic import DEV, Critic, load

EP = int(sys.argv[3]) if len(sys.argv) > 3 else 30
CROP = int(os.environ.get("CROP", "0"))  # train on random CROP px crops; held-out windows score as their mean logit


def net():
    c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU()]
    return nn.Sequential(*c(4, 64), *c(64, 64), nn.AvgPool2d(2), *c(64, 128), *c(128, 128), nn.AvgPool2d(2),
                         *c(128, 256), *c(256, 256), nn.AvgPool2d(2), *c(256, 256), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(256, 1)).to(DEV)


if __name__ == "__main__":
    torch.manual_seed(0)
    px = Critic().px  # Oklab by index, masked to inside
    (Mt, Pt, Yt), (Mh, Ph, Yh) = (load(f"{sys.argv[1]}/dump_{n}_{sys.argv[2]}.pkl") for n in ("train", "heldout"))
    Xt, Xh = (px(M, P).permute(0, 3, 1, 2).contiguous() for M, P in ((Mt, Pt), (Mh, Ph)))
    d = net()
    opt = torch.optim.AdamW(d.parameters(), 3e-4, weight_decay=0.05)
    for ep in range(EP):
        t0, tot = time.time(), 0.0
        for j in torch.randperm(len(Xt), device=DEV).split(64):
            x = Xt[j]
            if CROP:  # one random crop a window: the tile probes say the tell lives within 16 px
                o = torch.randint(0, 64 - CROP + 1, (2,)).tolist()
                x = x[:, :, o[0]:o[0] + CROP, o[1]:o[1] + CROP]
            x = torch.where(torch.rand(len(x), 1, 1, 1, device=DEV) < 0.5, x.flip(3), x)  # mirror: safe for scenes
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                l = nn.functional.binary_cross_entropy_with_logits(d(x)[:, 0].float(), Yt[j])
            opt.zero_grad(); l.backward(); opt.step(); tot += float(l) * len(j)
        d.eval()
        with torch.no_grad(), torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
            s = torch.cat([d(x)[:, 0].float() for x in Xh.split(128)]) if not CROP else torch.stack([torch.cat([d(x[:, :, a:a + CROP, b:b + CROP])[:, 0].float() for x in Xh.split(128)]) for a in range(0, 64 - CROP + 1, CROP // 2) for b in range(0, 64 - CROP + 1, CROP // 2)]).mean(0)
        d.train()
        print(f"epoch {ep}: train bce {tot / len(Xt):.4f}, held-out window auc {roc_auc_score(Yh.cpu(), s.cpu()):.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)

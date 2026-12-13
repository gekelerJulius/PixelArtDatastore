"""Does the reward head's gradient survive when it may only move pixels to another colour of the draw's own palette?
(todo/186, 2026-11-08). head_adversarial.py found +10.8 r from an invisible RMS 2/255 step, all of it erased by the
finish, because the move lived under one palette step. Here each pixel is a softmax over the finished draw's own
colours, ascended on r, and read back hard (argmax): every change is a whole colour swap, so no gain can hide below
the quantiser. A gain that beats the same number of random swaps, and survives the finish, is a gradient that a
palette-space generator step could use. CPU: CUDA_VISIBLE_DEVICES= env -u PYTHONPATH PYTHONPATH=. .venv/bin/python
probes/head_palette_attack.py
The cited run (todo/189) was stopped after 3 of its 8 draws: +48 r against -5 for random swaps on each."""
import json

import numpy as np
import torch

from pad.gen import reward
from probes import student_swap as sw

torch.manual_seed(0)
rng = np.random.default_rng(0)
caps = [p[0] for p in json.load(open("scratchpad/scene128/prompts.json"))]
z = np.load("scratchpad/student_bench/sduo4_h2g/samples.npz", allow_pickle=True)
E = torch.from_numpy(reward.text(caps)); f = reward.Feats("cpu")
h = reward._head()(); h.load_state_dict(torch.load("scratchpad/eam_reward/head_fakes_sduo4h2.pt")["head"]); h.requires_grad_(False)


def r(x, e):  # x (3,H,W) in [-1,1]
    s, d = f([x]); return h(s, d, e[None])[0]


def fin(x, cap):
    u8 = ((x + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return torch.from_numpy(sw.finish([u8], [cap], "cpu")[0][..., :3].astype(np.float32)).permute(2, 0, 1) / 127.5 - 1


STEPS, TAU, LR = (10, 30), 0.5, 2.0
# REGION=1: one set of logits per same-colour connected region (options A3), so a step recolours whole regions and
# cannot sprinkle pixels. Every run also reads the 10-step ascent back at a budget: only the 1% / 2% of pixels whose
# logit margin is largest are swapped (A4).
import os
REGION = os.environ.get("REGION") == "1"
rows = []
for i in [1, 2, 3, 5, 8, 13, 21, 34]:
    cap, e = caps[int(z["jobs"][i][0])], E[int(z["jobs"][i][0])]
    a = z["student"][i][..., :3]
    P, idx = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
    P = torch.from_numpy(P.astype(np.float32)) / 127.5 - 1                      # (K, 3)
    idx = torch.from_numpy(idx.reshape(a.shape[:2]))
    hard = lambda j: P[j].permute(2, 0, 1)
    with torch.no_grad():
        r0 = float(r(hard(idx), e))
    if REGION:
        from scipy import ndimage
        reg, nreg = torch.zeros(idx.shape, dtype=torch.long), 0
        for c in range(len(P)):
            lab, m = ndimage.label(idx.numpy() == c)
            reg[torch.from_numpy(lab > 0)] = torch.from_numpy(lab[lab > 0] - 1 + nreg).long(); nreg += m
        rc = torch.zeros(nreg, dtype=torch.long); rc[reg.view(-1)] = idx.view(-1)
        L = (torch.nn.functional.one_hot(rc, len(P)).float() * 4).requires_grad_()
        pix = lambda L: L[reg]
    else:
        L = (torch.nn.functional.one_hot(idx, len(P)).float() * 4).requires_grad_()  # starts on the draw
        pix = lambda L: L
    opt = torch.optim.Adam([L], lr=LR)
    out = [r0]; budget = []
    for n in range(1, max(STEPS) + 1):
        soft = (torch.softmax(pix(L) / TAU, -1) @ P).permute(2, 0, 1)
        loss = -r(soft, e)
        opt.zero_grad(); loss.backward(); opt.step()
        if n in STEPS:
            Lp = pix(L.detach()); j = Lp.argmax(-1)
            flip = (j != idx)
            # control: the same number of pixels swapped to a random other colour of the palette
            rj = idx.clone().view(-1); m = rng.choice(rj.numel(), int(flip.sum()), replace=False)
            rj[m] = (rj[m] + torch.from_numpy(rng.integers(1, len(P), len(m)))) % len(P); rj = rj.view(idx.shape)
            with torch.no_grad():
                out += [float(flip.float().mean()), float(-loss), float(r(hard(j), e)), float(r(fin(hard(j), cap), e)),
                        float(r(hard(rj), e))]
            if n == STEPS[0]:
                gain = (Lp.max(-1).values - Lp.gather(-1, idx[..., None])[..., 0]).view(-1)
                for q in (0.01, 0.02):
                    jb = idx.clone().view(-1); top = gain.topk(int(q * gain.numel())).indices
                    jb[top] = j.view(-1)[top]
                    with torch.no_grad():
                        budget.append(float(r(hard(jb.view(idx.shape)), e)) - r0)
            np.save(f"scratchpad/head_palette_attack{'_region' if REGION else ''}_{i}_{n}.npy", ((hard(j) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())
    out += budget
    rows.append(out); print(i, len(P), " ".join(f"{v:7.3f}" for v in out), flush=True)
a = np.array(rows)
print("r0 %.2f" % a[:, 0].mean())
for q, n in enumerate(STEPS):
    c = 1 + 5 * q
    print(f"{n:3d} steps: flipped {a[:, c].mean():.3f}  soft {a[:, c+1].mean()-a[:, 0].mean():+.2f}  "
          f"hard {a[:, c+2].mean()-a[:, 0].mean():+.2f}  hard+finish {a[:, c+3].mean()-a[:, 0].mean():+.2f}  "
          f"random swaps {a[:, c+4].mean()-a[:, 0].mean():+.2f}")
print("budget (10-step ascent, top pixels by margin): 1%% %+.2f  2%% %+.2f" % tuple(a[:, -2:].mean(0)))

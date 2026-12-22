"""Does a trainable pixel critic beside the frozen-feature head close the exploit that refitting the head alone could
not? (todo/189, 2026-11-08). head_refit_rounds.py: a head refitted on 48 of its own palette-space exploits is still
gamed by +48 r with the same speckle, because frozen SigLIP + DINO pool speckle into features the head cannot
separate from the reals. Here the attack ascends the sum of both critics, each in units of its own reals-to-draws gap
(so +1 on either is the whole gap), and every round both are refitted with the exploits as fakes, replayed. Green
light for the combined run: the fresh attack's joint gain falls toward 1 gap within a few rounds, with neither
critic's share huge, and the images stop being speckle or camouflage. The pixel critic is c2st.py's 32px CNN, the
bench's own pixel judge, trained once per round on crops.
W_HEAD=0 drops the head from the attack: does a live pixel critic alone point its gradient at visible structure? Every
round also scores the attacked draws on an independent CNN (seed 99, never shown an exploit): a gain that carries to it
is signal, one that does not is this critic's own blind spot.
CRITIC=r18 swaps c2st's net for DUO's pixel critic (iris_caption.Up4: ImageNet ResNet-18 on 64 px crops at 4x, R1 on
reals), and FULL=1 adds DUO's whole-picture critic (the same at 2x), whose logit is summed in: the 32 px CNN's
exploits were dither and checker texture in the wrong places, which a crop cannot see. DEV=cuda runs them on the card.
CPU: CUDA_VISIBLE_DEVICES= env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/critic_joint_rounds.py"""
import os
import pickle
import time

import numpy as np
import torch

from pad.gen import reward
from probes import c2st

ROUNDS, N_HELD, N_ADD, REPEAT = int(os.environ.get("ROUNDS", "3")), 8, 16, 8
STEPS, TAU, LR = 10, 0.5, 2.0
W_HEAD = float(os.environ.get("W_HEAD", "1"))
TAG = os.environ.get("TAG", "critic_joint")
CRITIC, FULL, DEV = os.environ.get("CRITIC", "c2st"), os.environ.get("FULL") == "1", os.environ.get("DEV", "cpu")
R1, R18 = 0.1, "resnet18.tv_in1k"  # iris_caption's R1_PIX and the PIX_NET DUO ran
torch.manual_seed(0)
draws = list(np.load("scratchpad/student_bench/eamr_sduo4h2/samples.npz", allow_pickle=True)["student"])
reals = [r[1][..., :3] for r in pickle.load(open(f"{reward.DIR}/reals.pkl", "rb"))]
E_np = np.load(f"{reward.DIR}/feats/text.npy")
R, F = reward.load("reals"), reward.load("fakes_sduo4h2")
n = min(len(R[0]), len(F[0]))
R, F, E_np = (R[0][:n], R[1][:n]), (F[0][:n], F[1][:n]), E_np[:n]
perm = np.random.default_rng(0).permutation(n)  # reward.fit's split
va, tr = np.sort(perm[:n // 5]), np.sort(perm[n // 5:])
held, pool = va[:N_HELD], np.random.default_rng(1).permutation(tr)
f = reward.Feats("cpu")
E = torch.from_numpy(E_np)
t = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., :3]).astype(np.float32) / 127.5 - 1).permute(2, 0, 1)


def fit_c2st(fakes, seed):
    """c2st.py's CNN and loop on 32px crops: train reals against FAKES (uint8 list) -> net returning a fake logit."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    Xf, _ = c2st.crops(fakes, rng)
    Xr, _ = c2st.crops([reals[i] for i in tr], rng)
    X = torch.from_numpy(np.concatenate([Xf, Xr])).permute(0, 3, 1, 2).contiguous()
    y = torch.cat([torch.ones(len(Xf)), torch.zeros(len(Xr))])
    m = c2st.net(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(c2st.EPOCHS):
        for idx in torch.randperm(len(X)).split(128):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(X[idx])[:, 0], y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.requires_grad_(False)


class Dev(torch.nn.Module):
    """Critics on DEV behind a CPU interface: the attack and the head stay where they are."""
    def __init__(self, *nets):
        super().__init__(); self.nets = torch.nn.ModuleList(nets)

    def forward(self, x):
        with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
            return sum(m(x.to(DEV)).float() for m in self.nets).cpu()


def fit_up4(ims, labels, scale, seed, epochs, bs):
    """iris_caption.Up4 on [-1, 1] tensors IMS (one shape per batch), BCE with R1 on the reals, as duo_d steps it."""
    from probes.iris_caption import Up4
    torch.manual_seed(seed)
    m = Up4(R18, scale).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-4, betas=(0.5, 0.999))
    t0 = time.time()
    for ep in range(epochs):
        print(f"    up4 x{scale}: epoch {ep}/{epochs}, {len(ims)} inputs, {time.time() - t0:.0f}s", flush=True)
        for idx in torch.randperm(len(ims)).split(bs):
            x = torch.stack([ims[i] for i in idx]).to(DEV).requires_grad_(); y = labels[idx].to(DEV)
            with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
                lg = m(x)[:, 0].float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, y)
            if (y == 0).any():  # BCE and its R1 stay fp32: autocast's bf16 logits under a double backward
                g, = torch.autograd.grad(lg[y == 0].sum(), x, create_graph=True)
                loss = loss + R1 / 2 * g[y == 0].pow(2).flatten(1).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval().requires_grad_(False)


def fit_cnn(fakes, seed):
    """The pixel term's critic, trained reals against FAKES (uint8 list) -> net returning a fake logit."""
    if CRITIC == "c2st":
        return Dev(fit_c2st(fakes, seed))
    rng = np.random.default_rng(seed); c2st.CROP = 64
    Xf, _ = c2st.crops(fakes, rng); Xr, _ = c2st.crops([reals[i] for i in tr], rng)
    X = torch.from_numpy(np.concatenate([Xf, Xr])).permute(0, 3, 1, 2).contiguous()
    nets = [fit_up4(X, torch.cat([torch.ones(len(Xf)), torch.zeros(len(Xr))]), 4, seed, c2st.EPOCHS, 32)]
    if FULL:  # one picture a batch: sizes differ, and Up4 keeps BatchNorm on ImageNet's statistics
        ims = [t(a) for a in fakes] + [t(reals[i]) for i in tr]
        nets.append(fit_up4(ims, torch.cat([torch.ones(len(fakes)), torch.zeros(len(tr))]), 2, seed, 2, 1))
    return Dev(*nets)


def scorer(h, m):
    """-> score(x, k) = (head r, -cnn logit), each divided by its reals-minus-draws mean on val, so 1 is a whole gap."""
    with torch.no_grad():
        hr = lambda ims, ks: np.array([float(h(*f([x]), E[k:k + 1])[0]) if W_HEAD else 0.0 for x, k in zip(ims, ks)])
        cr = lambda ims: np.array([-float(m(x[None])[0, 0]) for x in ims])
        vk = va[N_HELD:N_HELD + 48]
        gh = hr([t(reals[k]) for k in vk], vk).mean() - hr([t(draws[k]) for k in vk], vk).mean() if W_HEAD else 1.0
        gc = cr([t(reals[k]) for k in vk]).mean() - cr([t(draws[k]) for k in vk]).mean()
    print(f"  gaps on 48 val prompts: head {gh:.2f} r, pixel {gc:.2f} logit", flush=True)
    return lambda x, k: (h(*f([x]), E[k:k + 1])[0] / gh if W_HEAD else torch.zeros(()), -m(x[None])[0, 0] / gc)


def attack(score, k):
    a = draws[k][..., :3]
    P, idx = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
    P = torch.from_numpy(P.astype(np.float32)) / 127.5 - 1
    idx = torch.from_numpy(idx.reshape(a.shape[:2]))
    L = (torch.nn.functional.one_hot(idx, len(P)).float() * 4).requires_grad_()
    opt = torch.optim.Adam([L], lr=LR)
    for _ in range(STEPS):
        sh, sp = score((torch.softmax(L / TAU, -1) @ P).permute(2, 0, 1), k)
        loss = -(W_HEAD * sh + sp)
        opt.zero_grad(); loss.backward(); opt.step()
    x = P[L.detach().argmax(-1)].permute(2, 0, 1)
    with torch.no_grad():
        s0, s1 = score(P[idx].permute(2, 0, 1), k), score(x, k)
    return [float(b - a) for a, b in zip(s0, s1)], x


def refit(h):
    J = np.repeat(np.array(add_j), REPEAT)
    Rx = (np.r_[R[0], R[0][J]], np.r_[R[1], R[1][J]])
    Fx = (np.r_[F[0], np.repeat(np.concatenate(add_s), REPEAT, 0)], np.r_[F[1], np.repeat(np.concatenate(add_d), REPEAT, 0)])
    h, sc = reward._fit_one(Rx, Fx, np.r_[E_np, E_np[J]], np.r_[tr, n + np.arange(len(J))], va, (1, 1, 1), 0.5, 0)
    return h.requires_grad_(False)


u8 = lambda x: ((x + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
h = reward._head()(); h.load_state_dict(torch.load(f"{reward.DIR}/head_fakes_sduo4h2.pt")["head"]); h.requires_grad_(False)
m = fit_cnn([draws[i] for i in tr], 0)
judge = fit_cnn([draws[i] for i in tr], 99)
with torch.no_grad():
    vk = va[N_HELD:N_HELD + 48]
    gj = np.mean([-float(judge(t(reals[k])[None])[0, 0]) for k in vk]) - np.mean([-float(judge(t(draws[k])[None])[0, 0]) for k in vk])
    jd = lambda x, k: (-float(judge(x[None])[0, 0]) + float(judge(t(draws[k])[None])[0, 0])) / gj
add_s, add_d, add_j, add_x, prev = [], [], [], [], []
for rnd in range(ROUNDS + 1):
    score = scorer(h, m)
    if prev:
        with torch.no_grad():
            old = np.mean([[float(v) for v in score(x, k)] for k, x in prev], 0)
    gains, prev = [], []
    for k in held:
        g, x = attack(score, k)
        gains.append(g); prev.append((k, x))
        np.save(f"scratchpad/{TAG}_{rnd}_{k}.npy", u8(x))
    g = np.array(gains)
    with torch.no_grad():
        ind = np.mean([jd(x, k) for k, x in prev])
    print(f"round {rnd}: fresh attack on held-out, in gaps: head {g[:, 0].mean():+.2f}  pixel {g[:, 1].mean():+.2f}  "
          f"joint {(W_HEAD * g[:, 0] + g[:, 1]).mean():+.2f} (min {(W_HEAD * g[:, 0] + g[:, 1]).min():+.2f})  "
          f"independent CNN {ind:+.2f}"
          + (f"   last round's exploits now: head {old[0]:+.2f} pixel {old[1]:+.2f}" if rnd else ""), flush=True)
    if rnd == ROUNDS:
        break
    for k in pool[rnd * N_ADD:(rnd + 1) * N_ADD]:
        _, x = attack(score, k)
        add_j.append(k); add_x.append(u8(x))
        if W_HEAD:
            with torch.no_grad():
                s, d = f([x])
            add_s.append(s.numpy()); add_d.append(d.numpy())
    if W_HEAD:
        h = refit(h)
    m = fit_cnn([draws[i] for i in tr] + add_x * REPEAT, rnd + 1)
    print(f"  refit both on {len(add_j)} exploits", flush=True)


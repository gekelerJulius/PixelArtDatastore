"""Can a critic that is refitted on the generator's exploits close them faster than a gradient finds new ones?
(todo/189, 2026-11-08). head_palette_attack.py games the frozen head by +48 r with speckle of the draw's own
colours. Here the head is refitted, round by round, with each round's attacked draws added as fakes, and a fixed
set of held-out draws is attacked afresh against every round's head. Green light for a live critic: the fresh
attack's gain falls toward bench scale (the student-to-reals gap is ~10 r) within a few rounds, and the attacked
images stop being speckle. A fresh +40 every round means the frozen features have blind spots to spare.
CPU: CUDA_VISIBLE_DEVICES= env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/head_refit_rounds.py"""
import json
import os

import numpy as np
import torch

from pad.gen import reward

ROUNDS, N_HELD, N_ADD, REPEAT = int(os.environ.get("ROUNDS", "3")), 8, 16, 8  # REPEAT: the few exploits' weight
STEPS, TAU, LR = 10, 0.5, 2.0
torch.manual_seed(0)
caps = [p[0] for p in json.load(open(f"{reward.DIR}/prompts.json"))]
draws = list(np.load("scratchpad/student_bench/eamr_sduo4h2/samples.npz", allow_pickle=True)["student"])
E_np = np.load(f"{reward.DIR}/feats/text.npy")
R, F = reward.load("reals"), reward.load("fakes_sduo4h2")
n = min(len(R[0]), len(F[0]))
R, F, E_np = (R[0][:n], R[1][:n]), (F[0][:n], F[1][:n]), E_np[:n]
perm = np.random.default_rng(0).permutation(n)  # reward.fit's split, so val is the head's own held-out
va, tr = np.sort(perm[:n // 5]), np.sort(perm[n // 5:])
held, pool = va[:N_HELD], np.random.default_rng(1).permutation(tr)
f = reward.Feats("cpu")
E = torch.from_numpy(E_np)


def attack(h, k):
    """Draw K's palette-space ascent on head H -> (r0, r after, hard image (3,H,W))."""
    a = draws[k][..., :3]
    P, idx = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
    P = torch.from_numpy(P.astype(np.float32)) / 127.5 - 1
    idx = torch.from_numpy(idx.reshape(a.shape[:2]))
    r = lambda x: h(*f([x]), E[k:k + 1])[0]
    L = (torch.nn.functional.one_hot(idx, len(P)).float() * 4).requires_grad_()
    opt = torch.optim.Adam([L], lr=LR)
    for _ in range(STEPS):
        loss = -r((torch.softmax(L / TAU, -1) @ P).permute(2, 0, 1))
        opt.zero_grad(); loss.backward(); opt.step()
    x = P[L.detach().argmax(-1)].permute(2, 0, 1)
    with torch.no_grad():
        return float(r(P[idx].permute(2, 0, 1))), float(r(x)), x


h = reward._head()(); h.load_state_dict(torch.load(f"{reward.DIR}/head_fakes_sduo4h2.pt")["head"])
add_s, add_d, add_j, prev = [], [], [], []
for rnd in range(ROUNDS + 1):
    h.requires_grad_(False)
    if prev:  # did this head learn the last round's held-out exploits?
        with torch.no_grad():
            old = np.mean([float(h(*f([x]), E[k:k + 1])[0]) - r0 for k, r0, x in prev])
    gains, prev = [], []
    for k in held:
        r0, r1, x = attack(h, k)
        gains.append(r1 - r0); prev.append((k, r0, x))
        np.save(f"scratchpad/head_refit_{rnd}_{k}.npy", ((x + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())
    print(f"round {rnd}: fresh attack on held-out {np.mean(gains):+.2f} (min {min(gains):+.2f})"
          + (f"   last round's exploits under this head {old:+.2f}" if rnd else ""), flush=True)
    if rnd == ROUNDS:
        break
    for k in pool[rnd * N_ADD:(rnd + 1) * N_ADD]:  # this round's exploits, on train prompts, become fakes
        _, _, x = attack(h, k)
        with torch.no_grad():
            s, d = f([x])
        add_s.append(s.numpy()); add_d.append(d.numpy()); add_j.append(k)
    J = np.repeat(np.array(add_j), REPEAT)
    Rx = (np.r_[R[0], R[0][J]], np.r_[R[1], R[1][J]])
    Fx = (np.r_[F[0], np.repeat(np.concatenate(add_s), REPEAT, 0)], np.r_[F[1], np.repeat(np.concatenate(add_d), REPEAT, 0)])
    h, sc = reward._fit_one(Rx, Fx, np.r_[E_np, E_np[J]], np.r_[tr, n + np.arange(len(J))], va, (1, 1, 1), 0.5, 0)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(np.r_[np.ones(len(sc["real"])), np.zeros(len(sc["fake"]))], np.r_[sc["real"], sc["fake"]])
    print(f"  refit on {len(add_j)} exploits: val fake AUC {auc:.3f}, l2 {sc['l2']:g}", flush=True)

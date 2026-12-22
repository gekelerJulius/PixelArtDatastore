"""Is DUO chasing its critics in a circle? (owner, 2026-10-30: a critic too small to hold every tell at once can drop
an old tell to learn a new one, the generator brings the old one back, and the run loops below dataset level.)
DUO's replay is the last 512 fakes, about 40 min, and starts empty at each hourly restart, so a tell forgotten over
longer than that is not replayed back to the critics.

Every hourly critic (s{h}h.pt, plus last.pt) scores every hour's bench fakes against scene128's reals, both critics
separately -> an AUC matrix, rows = critic, columns = whose fakes. Later fakes are better, so a healthy later critic
flags an earlier hour's fakes at least as well as that hour's own critic did. Below the diagonal by more than 0.05
is a forgotten tell. The last row beside the bench's fresh C2ST is the capacity reading: a live critic near chance
while a classifier trained from scratch on the same samples still separates them means the live critic is behind.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python probes/duo_cycle.py
"""
import glob
import json
import os
import pickle
import re

import numpy as np

CKD = os.environ.get("CKD", "scratchpad/iris_scene_k2_duo")
FAKES = os.environ.get("FAKES", "scratchpad/iris_palsample/s128_duo_{h}h_retr_c3s6/samples.npz")
FORGET = 0.05
# The critics trained on reals snapped to 64 colours and on fakes before the draw's Potts finish; native reals (up to
# 560 colours) and finished draws put the live pixel critic below chance (0.426 on hour 5) on both counts at once.
ARM = os.environ.get("ARM", "raw_pal")
NCOL_CAP = 64


def load_critics():
    import torch

    from probes.iris_caption import SIG_LAYERS, Up4
    sn = torch.nn.utils.parametrizations.spectral_norm
    # crit_{h}h.pt: iris_caption writes one at each run's end (3.5 and 5.0 were lifted out of last.pt by hand)
    cks = sorted(glob.glob(f"{CKD}/crit_*.pt"), key=lambda p: float(re.findall(r"crit_([\d.]+)h", p)[0])) + [f"{CKD}/last.pt"]
    out = {}
    for p in cks:
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if "disc" not in sd:
            continue
        st, sd = sd.get("state", {}), sd["disc"]
        heads = torch.nn.ModuleList(torch.nn.Sequential(
            sn(torch.nn.Conv1d(1152, 128, 1)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 128, 9, padding=4)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 1, 1))) for _ in SIG_LAYERS)
        heads.load_state_dict({k[4:]: v.float() for k, v in sd.items() if k.startswith("sig.")})
        pix = Up4(os.environ.get("PIX_NET", "resnet18.tv_in1k"))
        pix.load_state_dict({k[4:]: v.float() for k, v in sd.items() if k.startswith("pix.")})
        name = os.path.basename(p)[:-3] + (f"@{st['train_s'] / 3600:.1f}h" if "train_s" in st else "")
        out[name] = (heads.eval(), pix.eval())
        del sd
    return out


def snap_real(a):
    """As iris_caption.real_nat: k-means to NCOL_CAP in OKLab when the real uses more."""
    import torch

    from probes.pixcolor import from_oklab, kmeans, nearest, oklab
    a = np.ascontiguousarray(a[..., :3])
    if len(np.unique(a.reshape(-1, 3), axis=0)) <= NCOL_CAP:
        return a
    lab = oklab(torch.from_numpy(a).float()[None] / 127.5 - 1)
    hard = from_oklab(nearest(lab.reshape(1, -1, 3), kmeans(lab.reshape(1, -1, 3), NCOL_CAP))).reshape(lab.shape)[0]
    return ((hard + 1) * 127.5).round().clamp(0, 255).byte().numpy()


def scores(imgs, critics, sig):
    """[(h, w, 3) uint8] -> {critic: (sig logits, pix logits)}, positive = real. Pixel: mean over 4 fixed 64 px crops."""
    import torch

    from probes.iris_caption import SIG_LAYERS
    rng = np.random.default_rng(0)
    got = {k: ([], []) for k in critics}
    for a in imgs:
        x = torch.from_numpy(a[..., :3].astype(np.float32) / 127.5 - 1)
        with torch.no_grad():
            hs = sig.m(pixel_values=sig.prep(x), output_hidden_states=True).hidden_states
            c = min(64, *a.shape[:2])
            crops = torch.stack([x[y:y + c, z:z + c].permute(2, 0, 1) for y, z in
                                 zip(rng.integers(a.shape[0] - c + 1, size=4), rng.integers(a.shape[1] - c + 1, size=4))])
            for k, (heads, pix) in critics.items():
                got[k][0].append(float(sum(h(hs[i].transpose(1, 2)).mean() for h, i in zip(heads, SIG_LAYERS))))
                got[k][1].append(float(pix(crops)[:, 0].mean()))
    return {k: (np.array(s), np.array(p)) for k, (s, p) in got.items()}


def forgotten(M, names, hours):
    """Cells where a later critic flags an hour's fakes worse than that hour's own critic did, by more than FORGET."""
    own = {h: names.index(n) for n in names for h in hours if n.startswith(f"crit_{h}.0h")}
    return [(names[r], h, M[own[h], c], M[r, c]) for c, h in enumerate(hours) if h in own
            for r in range(own[h] + 1, len(names)) if M[r, c] < M[own[h], c] - FORGET]


def main():
    import torch
    from sklearn.metrics import roc_auc_score

    from probes.pix_adv import Sig
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    critics = load_critics()
    names = list(critics)
    sig = Sig("cpu")
    sig.m.float()
    real = [snap_real(r[1]) for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    hours = sorted(int(re.findall(r"_(\d+)h_", p)[0]) for p in glob.glob(FAKES.format(h="*")))
    print(f"critics {names}; fakes from hours {hours}; {len(real)} reals", flush=True)
    sr = scores(real, critics, sig)
    M = {"sig": np.zeros((len(names), len(hours))), "pix": np.zeros((len(names), len(hours)))}
    for c, h in enumerate(hours):
        z = np.load(FAKES.format(h=h), allow_pickle=True)
        sf = scores([np.asarray(a)[..., :3].astype(np.uint8) for a in z[ARM]], critics, sig)
        for r, k in enumerate(names):
            for j, crit in enumerate(("sig", "pix")):
                M[crit][r, c] = roc_auc_score([1] * len(sr[k][j]) + [0] * len(sf[k][j]), np.r_[sr[k][j], sf[k][j]])
        print(f"  hour {h} fakes scored", flush=True)
    rep = {}
    for crit in ("sig", "pix"):
        print(f"\n{crit} critic AUC (rows critic, columns fakes of hour)\n{'':14s}" + "".join(f"{h:>8d}h" for h in hours))
        for r, k in enumerate(names):
            print(f"{k:14s}" + "".join(f"{v:9.3f}" for v in M[crit][r]))
        f = forgotten(M[crit], names, hours)
        print("forgotten: " + ("; ".join(f"{n} on hour {h}: {a:.3f} -> {b:.3f}" for n, h, a, b in f) or "none"))
        rep[crit] = {"auc": M[crit].round(4).tolist(), "forgotten": [list(map(str, x)) for x in f]}
    json.dump({"critics": names, "hours": hours, **rep}, open(f"{CKD}/cycle_{ARM}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

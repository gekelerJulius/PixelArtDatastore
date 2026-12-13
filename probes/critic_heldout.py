"""Does a trained live critic separate fakes from reals it never trained on? Each critic head in a crit_{h}h.pt scored on
three sets: TRAIN reals (rows the run drew), HELD reals (the bench's 128, which `hold` keeps out of training) and the
draws of DRAWDIR. AUC(held vs draws) is the critic as a judge; AUC(train vs held) is memory: above 0.5, the critic
learned which reals it has seen rather than what a real looks like, and no generator can fool it without copying one.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/critic_heldout.py CRIT.pt DRAWDIR"""
import json
import sys

import numpy as np


def auc(a, b):
    from scipy.stats import mannwhitneyu
    return mannwhitneyu(a, b).statistic / (len(a) * len(b))


def main(crit, drawdir, n=128):
    import os
    # the patches below miss something in the critics that still opened a CUDA context: 266 MiB beside a trainer
    # at 12.1 of 12.4 GB, which then hit the allocator's OOM path (2026-11-08)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(12)
    real_autocast = torch.autocast
    torch.autocast = lambda *a, **k: real_autocast("cpu", torch.bfloat16)  # the critics ask for cuda
    torch.nn.Module.cuda = lambda self, *a: self
    import pad.gen.critics as C
    from pad.gen import config, data
    from pad.gen.reals import snap
    from pad.gen.siglip import Sig
    C.Sig = lambda dev: Sig("cpu")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"], strict=False)  # a one-critic run drops the col head (w_col = 0); its AUC here is untrained noise
    hold = set(json.load(open(t.hold)))
    rows = data.load(t.min_side, t.max_side, t.pref)
    held = [r for r in rows if r[0] in hold][:n]
    rng = np.random.default_rng(0)
    area = t.tokens * 256 // (t.k * t.k)
    train = [rows[i] for i in rng.permutation(len(rows)) if rows[i][0] not in hold
             and rows[i][1].shape[0] * rows[i][1].shape[1] <= area][:n]
    del rows

    def nat(a):
        x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float() / 127.5 - 1
        if len(np.unique(a[..., :3].reshape(-1, 3), axis=0)) > t.ncol_cap:
            x = snap(x[None], t.ncol_cap)[0]
        return x
    sets = {"train": [nat(r[1]) for r in train], "held": [nat(r[1]) for r in held],
            "draws": [torch.from_numpy(np.asarray(a)[..., :3].copy()).permute(2, 0, 1).float() / 127.5 - 1
                      for a in np.load(f"{drawdir}/samples.npz", allow_pickle=True)["pal"]][:n]}
    out = {}
    with torch.no_grad():
        for name, xs in sets.items():
            r = np.random.default_rng(1)
            out[name] = {"sig": torch.cat([cr.sig_logit(xs[i:i + 8], False) for i in range(0, len(xs), 8)]).numpy(),
                         "pix": np.array([float(cr.pix_logit(cr.pix_crops([x], r, 4)).mean()) for x in xs]),
                         "full": np.array([float(cr.full_logit([x], r)) for x in xs]),
                         "col": cr.col_logit(xs).numpy()}
    np.savez(f"{drawdir}/critic_scores.npz", **out["draws"])  # per draw, to look at what a critic's AUC move is made of
    print(f"n train {len(sets['train'])} held {len(sets['held'])} draws {len(sets['draws'])}")
    for k in ("sig", "pix", "full", "col"):
        o = out
        print(f"{k:5s} AUC held>draws {auc(o['held'][k], o['draws'][k]):.3f}  train>draws {auc(o['train'][k], o['draws'][k]):.3f}"
              f"  train>held {auc(o['train'][k], o['held'][k]):.3f}   (logit means train {o['train'][k].mean():+.2f} held "
              f"{o['held'][k].mean():+.2f} draws {o['draws'][k].mean():+.2f})")


if __name__ == "__main__":
    main(*sys.argv[1:3])

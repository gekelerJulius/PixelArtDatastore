"""Where do the live critics catch the draws? Per-draw logits of each critic head (crit_{h}h.pt) on the draws of DRAWDIR and
on the bench's held-out reals, then AUC(held > draws) inside each tercile of canvas area, and the draws' logit against
colour count, and against a quoted string in the prompt. probes/critic_heldout.py says whether the critics separate the sets;
this says on which images.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/critic_tells.py CRIT.pt DRAWDIR"""
import json
import re
import sys

import numpy as np


def main(crit, drawdir, n=128):
    import torch
    from scipy.stats import spearmanr
    torch.set_num_threads(12)
    real_autocast = torch.autocast
    torch.autocast = lambda *a, **k: real_autocast("cpu", torch.bfloat16)
    torch.nn.Module.cuda = lambda self, *a: self
    import pad.gen.critics as C
    from pad.gen import config, data
    from pad.gen.reals import snap
    from pad.gen.siglip import Sig
    from probes.critic_heldout import auc
    C.Sig = lambda dev: Sig("cpu")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"])
    hold = set(json.load(open(t.hold)))
    held = [r for r in data.load(t.min_side, t.max_side, t.pref) if r[0] in hold][:n]
    z = np.load(f"{drawdir}/samples.npz", allow_pickle=True)
    draws = [np.asarray(a)[..., :3].copy() for a in z["pal"]][:n]
    caps = json.load(open("scratchpad/scene128_retr/prompts.json"))
    caps = [c if isinstance(c, str) else c[0] for c in caps]
    caps = [caps[j[0]] for j in z["jobs"]][:n]

    def x(a):
        v = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float() / 127.5 - 1
        return snap(v[None], t.ncol_cap)[0] if len(np.unique(a[..., :3].reshape(-1, 3), axis=0)) > t.ncol_cap else v

    def score(arrs):
        xs, r = [x(a) for a in arrs], np.random.default_rng(1)
        with torch.no_grad():
            return {"sig": torch.cat([cr.sig_logit(xs[i:i + 8], False) for i in range(0, len(xs), 8)]).numpy(),
                    "pix": np.array([float(cr.pix_logit(cr.pix_crops([v], r, 4)).mean()) for v in xs]),
                    "full": np.array([float(cr.full_logit([v], r)) for v in xs])}
    sd, sh = score(draws), score([r[1] for r in held])
    area = lambda arrs: np.array([a.shape[0] * a.shape[1] for a in arrs])  # noqa: E731
    ad, ah = area(draws), area([r[1] for r in held])
    edges = np.quantile(ah, [1 / 3, 2 / 3])
    td, th = np.digitize(ad, edges), np.digitize(ah, edges)
    ncol = np.array([len(np.unique(a.reshape(-1, 3), axis=0)) for a in draws])
    text = np.array([bool(re.search(r"[\"'“].+?[\"'”]", c)) for c in caps])
    print(f"n draws {len(draws)} held {len(held)}; area terciles split at {edges.astype(int).tolist()}; "
          f"{int(text.sum())} draws have a quoted string")
    for k in sd:
        by = "  ".join(f"T{i} {auc(sh[k][th == i], sd[k][td == i]):.2f} (n {int((td == i).sum())})" for i in range(3))
        print(f"{k:5s} AUC held>draws by area tercile: {by}   rho(draw logit, log area) {spearmanr(sd[k], np.log(ad))[0]:+.2f}"
              f"  rho(draw logit, colours) {spearmanr(sd[k], ncol)[0]:+.2f}"
              f"  quoted-text draws {sd[k][text].mean():+.2f} others {sd[k][~text].mean():+.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

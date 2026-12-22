"""Can the critics' VERDICT carry the training the gradient cannot? snap_efficacy.py gen LORA OUT N M draws M seeds of each of
N prompts. Here every draw is scored by sig, pix and full (CPU, fp32), and per prompt the draw one critic likes best is
compared with a random draw of the same prompt, on the OTHER critics: if picking by sig raises pix and full, the critics
agree on what better means and a best-of-M / preference loss has something to learn from. Also the within-prompt spread
against the between-prompt one: a verdict can only rank what differs across seeds.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/best_of_m.py CRIT.pt OUT.npz M"""
import sys

import numpy as np


def main(crit, path, m):
    import contextlib

    import torch
    torch.set_num_threads(12)
    torch.autocast = lambda *a, **k: contextlib.nullcontext()
    torch.nn.Module.cuda = lambda self, *a: self
    import pad.gen.critics as C
    from pad.gen import config
    from pad.gen.siglip import Sig
    C.Sig = lambda dev: Sig("cpu")
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"])
    cr.sig.m.float()
    z, m, r = np.load(path, allow_pickle=True), int(m), np.random.default_rng(0)
    s = {k: [] for k in ("sig", "pix", "full")}
    with torch.no_grad():
        for fin in z["fin"]:
            x = torch.from_numpy(np.ascontiguousarray(fin[..., :3])).permute(2, 0, 1).float() / 127.5 - 1
            s["sig"].append(float(cr.sig_logit([x], False)[0]))
            s["pix"].append(float(cr.pix_logit(cr.pix_crops([x], np.random.default_rng(0), 8)).mean()))
            s["full"].append(float(cr.full_logit([x], np.random.default_rng(0))[0]))
    S = {k: np.array(v).reshape(-1, m) for k, v in s.items()}  # (prompt, seed)
    print(f"{S['sig'].shape[0]} prompts x {m} seeds")
    for k, v in S.items():
        print(f"{k:5s} mean logit {v.mean():+.3f}  within-prompt SD {v.std(1, ddof=1).mean():.2f}  between-prompt SD {v.mean(1).std():.2f}")
    print("picking by column (rows) -> mean logit change on each critic vs a random seed (columns), in that critic's within-prompt SDs:")
    for pick in S:
        best = S[pick].argmax(1)
        row = []
        for k, v in S.items():
            gain = v[np.arange(len(v)), best] - v.mean(1)
            row.append(f"{k} {gain.mean() / v.std(1, ddof=1).mean():+.2f}")
        print(f"  by {pick:5s}: " + "  ".join(row))


if __name__ == "__main__":
    main(*sys.argv[1:4])

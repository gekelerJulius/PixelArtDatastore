"""Which windows collapse into noise in the full chain, and is it the prior's plan or A? chain2 (the prior's plan and
palette) against the real-plan reads of the same A (hold1) on the same bench windows and gate seeds 100-400. Per
window: the share of inside pixels that are a region alone (lone) and the region count, drawn and real. A window is
noise when its lone share is over LONE, or fragmented when it draws more than FRAG times the real window's regions
(the real count from the real-plan read: chain2's 'real' links are a stand-in). If the chain's noisy windows are noisy
with the real plan too, A makes the noise; if only with the prior's plan, the plan does.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.collapse_source"""
import glob
import json

import numpy as np

SEEDS = (100, 200, 300, 400)
LONE = 0.25
FRAG = 2.0
RUNS = {"prior": ["scratchpad/chain2"], "real": ["scratchpad/lsd1/read", "scratchpad/base2/read"]}


def per_window(d, ins):
    import torch
    from pad.gen.edgecol import nets as N
    z = np.load(f"{d}links.npz")
    v = torch.from_numpy(z["valid"])
    out = {}
    for which in ("drawn", "real"):
        lab = N.labels(torch.from_numpy(z[which]) & v, ins).numpy()
        rows = []
        for i in range(len(lab)):
            s = np.bincount(lab[i][ins[i].numpy()])
            s = s[s > 0]
            rows.append(((s == 1).sum() / s.sum(), len(s)))
        out[which] = np.array(rows)
    return out


def main():
    from pad.gen.edgecol import eval as E, nets as N
    ins = E.load_bench("cpu")["btk"] != N.OUTT
    got = {}
    for run, dirs in RUNS.items():
        for d in sorted(sum((glob.glob(f"{r}/*/") for r in dirs), [])):
            sp = json.load(open(f"{d}spec.json"))
            s = sp.get("spec", sp).get("seed")
            if s in SEEDS and (run, s) not in got and ("chain2" not in d or "both" in d):
                got[run, s] = per_window(d, ins)
    real_lone = np.concatenate([got["real", s]["real"][:, 0] for s in SEEDS])
    print(f"reals: lone share > {LONE} in {np.mean(real_lone > LONE):.3f} of windows")
    for run in RUNS:
        x = np.concatenate([got[run, s]["drawn"] for s in SEEDS])
        print(f"{run} plan: noisy {np.mean(x[:, 0] > LONE):.3f}, mean lone {x[:, 0].mean():.4f}, regions {x[:, 1].mean():.1f}"
              f" (real {np.concatenate([got[run, s]['real'][:, 1] for s in SEEDS]).mean():.1f})")
    p, r = (np.stack([got[k, s]["drawn"][:, 0] for s in SEEDS]) for k in RUNS)  # (seeds, windows)
    np_, nr = p > LONE, r > LONE
    print(f"noisy with the prior's plan: {np_.sum()} draws; of those, also noisy with the real plan (same window, seed):"
          f" {(np_ & nr).sum()}; windows noisy on >= 2 seeds: prior {(np_.sum(0) >= 2).sum()}, real {(nr.sum(0) >= 2).sum()}")
    print(f"per-window lone, prior vs real plan: corr {np.corrcoef(p.mean(0), r.mean(0))[0, 1]:.3f}")
    n_real = np.stack([got["real", s]["real"][:, 1] for s in SEEDS])
    fp, fr = (np.stack([got[k, s]["drawn"][:, 1] for s in SEEDS]) / n_real for k in RUNS)
    print(f"fragmented (> {FRAG}x the real regions): prior {np.mean(fp > FRAG):.3f}, real plan {np.mean(fr > FRAG):.3f};"
          f" merged (< 1/{FRAG}x): prior {np.mean(fp < 1 / FRAG):.3f}, real plan {np.mean(fr < 1 / FRAG):.3f};"
          f" corr of the ratio {np.corrcoef(fp.mean(0), fr.mean(0))[0, 1]:.3f}")
    worst = np.argsort(-p.mean(0))[:12]
    print("worst windows (prior lone / real-plan lone / real lone):",
          " ".join(f"{w}:{p.mean(0)[w]:.2f}/{r.mean(0)[w]:.2f}/{real_lone.reshape(4, -1)[:, w].mean():.2f}" for w in worst))


if __name__ == "__main__":
    main()

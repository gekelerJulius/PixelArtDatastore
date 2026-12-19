# End-order item 4 (owner 2026-11-21): does the scene prior's palette carry the colour-count and value-range gap the
# chain shows (colours a draw -0.31 to -0.40 IQR, B's Lrange gap ~ -0.1)? On the scorer's 512 held scenes (one window
# each, real caption), the prior draws palette + plan per seed; per scene, the drawn palette's colour count, Oklab L
# range (max - min of used colours), L mean, chroma mean and spread are compared with the scene's real palette, paired,
# as mean difference with a 95% CI. The real palette's own codebook rounding (KC) is the reference both sides share.
# COLD_P / COLD_PAL set: draw with cold_start.draw_p, the deploy sampler (part 18: plan cells 0.8:0.3, palette 1:0).
# Also prints the plan stats (distinct codes, equal neighbours) of the drawn against the real plans.
# usage: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/prior_palette_read.py
import os
import sys

import numpy as np
import torch

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault("COND", "cap")
import scene_prior as SP  # noqa: E402


def stats(p, KC):
    """palette ids (b, 64) -> {name: (b,)}: count, L range, L mean, chroma mean, chroma std of the used colours"""
    u = p != SP.UNUSED
    lab = KC[p.clamp(max=SP.NK - 1)]
    L, C = lab[..., 0], lab[..., 1:].norm(dim=-1)
    n = u.sum(1).clamp(min=1)
    inf = torch.tensor(float("inf"))
    cm = (C * u).sum(1) / n
    return {"count": u.sum(1).float(), "Lrange": torch.where(u, L, -inf).amax(1) - torch.where(u, L, inf).amin(1),
            "Lmean": (L * u).sum(1) / n, "chroma": cm, "chroma_sd": (((C - cm[:, None]) ** 2 * u).sum(1) / n).sqrt()}


def main():
    SCENE = os.environ.get("SCENE", "scratchpad/scene_prior/cap")
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    S = SP.Data()
    KC = torch.from_numpy(np.load(f"{SCENE}/colour_k{SP.NK}.npy")).float()
    hv = np.flatnonzero(S.held & S.realcap)
    ev = hv[np.unique(S.row[hv], return_index=True)[1]][:512]
    pal, cells, geo, c, _ = S.batch(ev, KC, "cpu", np.random.default_rng(5), full=True)
    prior = SP.SceneNet().eval()
    ck = torch.load(os.environ.get("PRIOR", f"{SCENE}/best.pt"), map_location="cpu")["ema"]
    prior.load_state_dict({k[7:]: v for k, v in ck.items() if k.startswith("module.")})
    real = stats(pal, KC)
    on = torch.ones(len(ev), dtype=torch.bool)
    print(f"real palettes ({len(ev)} held scenes): " + "  ".join(f"{k} {float(v.mean()):.3f}" for k, v in real.items()), flush=True)
    draw = SP.draw
    if "COLD_P" in os.environ:
        import cold_start as CS
        draw = CS.draw_p
    _, rd, re = SP.plan_stats(cells)
    for seed in (1000, 1001):
        with torch.no_grad():
            p, q = (torch.cat(t) for t in zip(*[draw(prior, cells[i:i + 128], geo[i:i + 128], c[i:i + 128], on[i:i + 128], seed=seed)
                                               for i in range(0, len(ev), 128)]))
        dr = stats(p, KC)
        print(f"seed {seed} drawn - real, paired (mean +- 95% CI; real IQR): " + "  ".join(
            f"{k} {float((dr[k] - real[k]).mean()):+.3f}+-{1.96 * float((dr[k] - real[k]).std()) / len(ev) ** .5:.3f} "
            f"({float(real[k].quantile(.75) - real[k].quantile(.25)):.3f})" for k in real), flush=True)
        print(f"  share of scenes with fewer colours {float((dr['count'] < real['count']).float().mean()):.2f}, more "
              f"{float((dr['count'] > real['count']).float().mean()):.2f}; narrower L range "
              f"{float((dr['Lrange'] < real['Lrange'] - 1e-6).float().mean()):.2f}", flush=True)
        _, dd, de = SP.plan_stats(q)
        print(f"  plan: distinct codes {dd:.1f} (real {rd:.1f}), equal neighbours {de:.3f} (real {re:.3f})", flush=True)


if __name__ == "__main__":
    main()

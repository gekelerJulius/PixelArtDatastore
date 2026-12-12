# CPU kill-gate for best-of-k scene plans (part 18) before the card's chain read: on the scorer's 512 held scenes (one
# window each, real caption, unseen by the prior and the scorer), the prior draws K (palette, plan) per caption and
# plan_scorer keeps its top one. The scorer cannot judge its own pick, so an independent judge does: a fixed hand
# feature (plan codes' PKC vectors pooled on a 4 x 4 grid, plus the used colours' Oklab mean and spread) ranks the
# scene's own real plan among the 512. Best-of-k helps if the kept draw ranks its own scene higher than a random
# candidate does, without moving the plan stats (distinct codes, equal neighbours, colour count) away from real.
# usage: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= BOK_K=8 bok_gate.py
import os
import sys

import numpy as np
import torch
from torch.nn import functional as Fn

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault("COND", "cap")
import plan_scorer as PS  # noqa: E402
import scene_prior as SP  # noqa: E402


def ema(path):
    return {k[7:]: v for k, v in torch.load(path, map_location="cpu")["ema"].items() if k.startswith("module.")}


def main():
    K, SCENE = int(os.environ.get("BOK_K", "8")), os.environ.get("SCENE", "scratchpad/scene_prior/cap")
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    S = SP.Data()
    KC = torch.from_numpy(np.load(f"{SCENE}/colour_k{SP.NK}.npy"))
    hv = np.flatnonzero(S.held & S.realcap)
    ev = hv[np.unique(S.row[hv], return_index=True)[1]][:512]
    pal, cells, geo, c, _ = S.batch(ev, KC, "cpu", np.random.default_rng(5), full=True)
    prior, sc = SP.SceneNet().eval(), PS.Scorer().eval()
    prior.load_state_dict(ema(f"{SCENE}/best.pt")); sc.load_state_dict(ema(os.environ.get("BOK_SCORER", "scratchpad/plan_scorer/best.pt")))
    PKC = Fn.normalize(torch.from_numpy(np.load(os.environ.get("PLAN_K", "scratchpad/plan_k1024_s64.npy"))).float(), dim=-1)

    def feat(p, q):
        """the judge's (b, F) unit vector: mean PKC per 4 x 4 block of the 16 x 16 plan, colours' Oklab mean and std"""
        ins = (q != SP.PK).float()
        v = PKC[q.clamp(max=SP.PK - 1)] * ins[..., None]
        blk = Fn.avg_pool2d(v.view(-1, 16, 16, v.shape[-1]).permute(0, 3, 1, 2), 4).flatten(1)
        u = (p != SP.UNUSED).float()[..., None]
        lab = KC[p.clamp(max=SP.NK - 1)] * u
        m = lab.sum(1) / u.sum(1).clamp(min=1)
        sd = (((lab - m[:, None]) ** 2 * u).sum(1) / u.sum(1).clamp(min=1)).sqrt()
        return torch.cat([Fn.normalize(blk, dim=-1), Fn.normalize(torch.cat([m, sd], -1), dim=-1)], -1) / 2 ** 0.5

    real = feat(pal, cells)

    def rank(f):
        """per scene, how many other real plans the judge puts closer to this draw than its own (0 = own is nearest)"""
        s = f @ real.T
        return (s > s.diag()[:, None]).sum(1).float()

    on = torch.ones(len(ev), dtype=torch.bool)
    cand, score = [], []
    with torch.no_grad():
        for j in range(K):
            ps, qs = [], []
            for i in range(0, len(ev), 128):
                sl = slice(i, i + 128)
                p, q = SP.draw(prior, cells[sl], geo[sl], c[sl], on[sl], seed=1000 + j)
                ps.append(p); qs.append(q)
            p, q = torch.cat(ps), torch.cat(qs)
            cand.append((p, q)); score.append(sc.score(p, q, geo, c))
            print(f"candidate {j}: mean score {float(score[-1].mean()):.2f}", flush=True)
    s = torch.stack(score)
    print(f"score spread across candidates: mean per-caption std {float(s.std(0).mean()):.3f}, between-caption std {float(s.mean(0).std()):.3f}; "
          f"real plans score {float(sc.score(pal, cells, geo, c).mean()):.2f}", flush=True)
    best = s.argmax(0)
    ar = torch.arange(len(ev))
    kp, kq = torch.stack([p for p, _ in cand])[best, ar], torch.stack([q for _, q in cand])[best, ar]
    rk = torch.stack([rank(feat(p, q)) for p, q in cand])
    rk_kept = rank(feat(kp, kq))

    def stats(p, q):
        _, dist, eq = SP.plan_stats(q)
        return f"distinct {dist:.1f}  nbr_eq {eq:.3f}  colours {float((p != SP.UNUSED).sum(1).float().mean()):.1f}"

    print(f"judge rank of own scene (of {len(ev)}; chance mean {(len(ev) - 1) / 2:.0f}): random candidate mean {float(rk.mean()):.1f} "
          f"median {float(rk.median()):.0f} R@1 {float((rk == 0).float().mean()):.3f} R@10 {float((rk < 10).float().mean()):.3f}", flush=True)
    print(f"  kept (best-of-{K}): mean {float(rk_kept.mean()):.1f} median {float(rk_kept.median()):.0f} R@1 {float((rk_kept == 0).float().mean()):.3f} "
          f"R@10 {float((rk_kept < 10).float().mean()):.3f}", flush=True)
    d = (rk.mean(0) - rk_kept).numpy()
    print(f"  per-scene rank gain kept vs mean candidate: {d.mean():.1f} +- {1.96 * d.std() / len(d) ** 0.5:.1f} (95% CI)", flush=True)
    for k2 in (2, 4):  # the gain curve: best of the first k2 candidates
        b2 = s[:k2].argmax(0)
        r2 = rk[:k2][b2, ar]
        print(f"  best-of-{k2}: judge rank mean {float(r2.mean()):.1f} R@10 {float((r2 < 10).float().mean()):.3f}", flush=True)
    print(f"plan stats: real {stats(pal, cells)}", flush=True)
    print(f"            random candidate {stats(*cand[0])}", flush=True)
    print(f"            kept {stats(kp, kq)}", flush=True)


if __name__ == "__main__":
    main()

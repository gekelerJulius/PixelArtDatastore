"""Rank best-of-k drafts by a critic, not by Rand alone (owner 2026-11-26, after refit1 lost). Rand sees only regions:
refit1's Rand-best drafts had the worst's lone-pixel share (0.036 both), so its pick buys no stroke or colour quality.
pick2's RGB critic was the one ranker that won DINO and CLIP together. Gate before a refit2 pool: does a critic, or
critic + Rand, pick drafts the judges like better than Rand's pick?

1. The critic (pick2's: ConvNeXt-T, kept at its best held AUC) learns the real training windows against refit1's
   pool drafts of them (half redrawn by hold1 at 64 steps, coloured by ddo_b2; best and worst both), so it sees the
   kind of draft it will rank. The real windows come back by replaying pool.py's rng (checked on the palettes).
2. It re-ranks bok1's K drafts of each bench window (OUT_DIR s64 or s512) and the judges read: the first draft, Rand's
   pick, the critic's, and the sum of both ranks.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.critic_rank OUT
    env POOL (scratchpad/refit1/pool.npz), SEED (11, the pool's), BOK (scratchpad/bok1), STEPS (4000)"""
import glob
import json
import os
import pickle
import sys

import numpy as np


def main(out):
    import timm
    import torch
    from sklearn.metrics import roc_auc_score
    from pad.gen import config
    from pad.gen.colour import from_oklab
    from pad.gen.edgecol import nets as N, train as TR
    from pad.gen.edgecol.data import Data
    from pad.gen.edgecol.eval import load_bench
    from pad.gen.judges import Judges
    from probes.palette.rand_pick import rand_err
    F_ = torch.nn.functional
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(12)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pool, seed, bok = os.environ.get("POOL", "scratchpad/refit1/pool.npz"), int(os.environ.get("SEED", 11)), \
        os.environ.get("BOK", "scratchpad/bok1")
    steps = int(os.environ.get("STEPS", 4000))

    def render(tk, pv):  # (b, G, G) tokens -> (b, 3, G, G) uint8 by each window's own Oklab palette, 0 outside (pick2's)
        lab = pv[torch.arange(len(tk))[:, None, None], tk.clamp(max=N.OUTT - 1)]
        rgb = ((from_oklab(lab) + 1) / 2).clamp(0, 1) * 255
        return torch.where((tk != N.OUTT)[..., None], rgb, 0).round().byte().permute(0, 3, 1, 2)

    # 1. reals by replaying the pool's rng, drafts from the pool
    P = np.load(pool)
    r = config.load("pad/gen/recipes/edgecol_a.toml", TR.Train)
    data = Data(r.data, r.plan_k, "cpu")
    rng = np.random.default_rng(seed)
    idx = rng.choice(data.pool, len(P["rows"]), replace=False)
    assert np.array_equal(idx, P["rows"]), "the pool was drawn with another seed or n"
    reals = []
    for i in range(0, len(idx), 64):
        m, pv, _ = data.batch(idx[i:i + 64], rng)
        assert torch.allclose(pv, torch.from_numpy(P["pv"][i:i + 64])), "replay drifted from the pool"
        reals.append(render(m, pv))
    del data
    pv = torch.from_numpy(P["pv"])
    Xr = torch.cat(reals)
    Xf = torch.cat([render(torch.from_numpy(P["fm"]), pv), render(torch.from_numpy(P["wm"]), pv)])
    nh = 256  # held windows: their real and both drafts stay out of training
    tr_r, tr_f = Xr[nh:], torch.cat([Xf[nh:len(Xr)], Xf[len(Xr) + nh:]])
    ho_r, ho_f = Xr[:nh], torch.cat([Xf[:nh], Xf[len(Xr):len(Xr) + nh]])
    print(f"critic data: {len(tr_r)} reals, {len(tr_f)} drafts; held {nh} windows", flush=True)

    # 2. the critic, as critic_pick's: logit > 0 says draft
    torch.manual_seed(0)
    net = timm.create_model("convnext_tiny", pretrained=True, num_classes=1).to(dev)
    c = net.pretrained_cfg
    mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in (c["mean"], c["std"]))
    fwd = lambda x: net((x.float().to(dev).repeat_interleave(2, 2).repeat_interleave(2, 3) / 255 - mean) / std)[:, 0]  # noqa: E731
    opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=0.05)
    g = torch.Generator().manual_seed(0)

    def score(x):
        net.eval()
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            return torch.cat([fwd(x[j:j + 128]).float().cpu() for j in range(0, len(x), 128)]).numpy()

    yh = np.r_[np.ones(len(ho_f)), np.zeros(nh)]
    held_auc, best = -1.0, None
    for step in range(1, steps + 1):
        net.train()
        y = (torch.rand(32, generator=g) < 0.5).float()  # balanced by a coin per row: drafts outnumber reals 2:1
        x = torch.where(y[:, None, None, None].bool(), tr_f[torch.randint(len(tr_f), (32,), generator=g)],
                        tr_r[torch.randint(len(tr_r), (32,), generator=g)])
        x = torch.rot90(x, int(torch.randint(4, (1,), generator=g)), (2, 3))
        x = x.flip(3) if torch.rand(1, generator=g) < 0.5 else x
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            o = fwd(x)
        loss = F_.binary_cross_entropy_with_logits(o.float(), y.to(dev))
        opt.zero_grad(), loss.backward(), opt.step()
        if step % 250 and step != steps:
            continue
        auc = float(roc_auc_score(yh, np.r_[score(ho_f), score(ho_r)]))
        print(f"critic step {step}: held AUC {auc:.3f} (train loss {float(loss):.3f})", flush=True)
        if auc > held_auc:
            held_auc, best = auc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    torch.save(best, f"{out}/critic.pt")
    print(f"critic: best held AUC {held_auc:.3f}", flush=True)

    # 3. re-rank bok1's drafts; the judges read each pick
    bench = load_bench("cpu")
    J = Judges(bench["reals"], dev, real_f=bench["real_f"], pixel=False)  # pixel_auc would flatter a pixel ranker
    res = {"held_auc": held_auc}
    for st in ("s64", "s512"):
        dirs = sorted(glob.glob(f"{bok}/{st}/*/"))
        draws, err = [], []
        for d in dirs:
            z = np.load(f"{d}/links.npz")
            err.append(rand_err(z["drawn"], z["real"], z["valid"]))
            draws.append([np.asarray(x)[..., :3].astype(np.uint8) for x in pickle.load(open(f"{d}/draws.pkl", "rb"))["draw"]])
        err = np.stack(err)

        def pad(im):  # the critic's view: top-left, 0 outside, as render's
            o = np.zeros((64, 64, 3), np.uint8)
            o[:im.shape[0], :im.shape[1]] = im
            return torch.from_numpy(o).permute(2, 0, 1)
        S = np.stack([score(torch.stack([pad(im) for im in dk])) for dk in draws])  # (K, b), high = drafty
        rk = lambda a: a.argsort(0).argsort(0)  # noqa: E731
        both = rk(err) + rk(S)
        print(f"{st}: {len(dirs)} drafts; Spearman of Rand and critic ranks within windows "
              f"{np.mean([np.corrcoef(rk(err)[:, j], rk(S)[:, j])[0, 1] for j in range(err.shape[1])]):.3f}", flush=True)
        res[st] = {}
        for name, pick in (("first", np.zeros(err.shape[1], int)), ("rand", err.argmin(0)), ("critic", S.argmin(0)),
                           ("both", both.argmin(0)), ("critic_worst", S.argmax(0))):
            m = J([draws[k][j] for j, k in enumerate(pick)])
            res[st][name] = {k: float(v) for k, v in m.items() if not isinstance(v, str)}
            print(f"  {name:12s} " + " ".join(f"{k} {v:.3f}" for k, v in res[st][name].items()
                                             if k in ("dino_fd32", "clip_fd32", "struct_auc", "stroke_auc", "stat_gap",
                                                      "lone1", "colour_auc", "pixel_auc")), flush=True)
    json.dump(res, open(f"{out}/critic_rank.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

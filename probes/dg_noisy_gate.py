"""todo/185's kill-gate and head fit: can a linear head on Iris's own tokens tell a real noised to t from the deploy
sampler's state at t, per solver step? 170(d) asked it of finished fakes noised by hand and got 0.931 / 0.906 / 0.885
at t 0.1 / 0.3 / 0.5 (past-ddo.md, "(d)'s gate"), against a model 50 h older and only up to 0.5.

Draws N training captions (never the bench's) at their real's canvas with the deploy recipe, and at every solver
step reads pad.gen.dg.feats of three things under the same caption, LoRA and t: the sampler's state (traj), the
caption's real noised to t (real), and after the draw its finished image noised to t (fwd, DG's own construction,
which the theorem assumes equals traj). Reports 5-fold AUC per step for real/traj, real/fwd and fwd-trained heads
scoring traj, then fits the heads pad.gen.dg.Guide loads on all N.

  GPU:  ./gpu-job.sh dg-gate env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/dg_noisy_gate.py LORA OUT [N]
  CPU, again from OUT/feats.npz:  python probes/dg_noisy_gate.py --fit OUT

A refit round draws the same N captions under a guide's heads and fits on the union of every round's fakes, so the
heads learn that what the last guidance exploited is fake (strength 16 on the round-0 traj head wrecked the images
and still raised its logit to +8):
  ... probes/dg_noisy_gate.py LORA OUT1 N --guide OUT0/dg_fwd.pt --w 16 --prev OUT0"""
import json
import os
import sys

import numpy as np

RECIPE = "pad/gen/recipes/deploy.toml"


def draw(lora, out, n, guide=None):
    import torch

    from pad.gen import config, data, draw, iris, style
    from pad.gen.dg import feats
    from pad.gen.reals import snap
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    d = config.load(RECIPE, config.Draw)
    area = t.tokens * 256 // (t.k * t.k)
    with open(t.hold) as f:
        hold = set(json.load(f))
    # tagged over the whole set, as the trainer does: its style terciles are the set's
    rows = [r for r in style.tagged([r for r in data.load(t.min_side, t.max_side, t.pref) if r[1].size // 3 <= area])
            if r[0] not in hold]
    rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))[:n]]
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/prompts.json", "w") as f:
        json.dump([[c, a.shape[0], a.shape[1]] for _, a, c in rows], f)

    def disp(x):  # (1, 3, h, w) [-1, 1] native -> display, as iris.up
        return x.cuda().repeat_interleave(d.k, 2).repeat_interleave(d.k, 3)

    reals = []
    for _, a, _ in rows:
        x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float()[None] / 127.5 - 1
        if len(np.unique(a[..., :3].reshape(-1, 3), axis=0)) > t.ncol_cap:  # as the trainer's reals (pad.gen.reals)
            x = snap(x, t.ncol_cap)
        reals.append(x)
    g = torch.Generator("cuda").manual_seed(0)
    rec = {"traj": {}, "real": {}, "cond": {}}

    def hook(model, x, tm, y, mask, v, ps):
        tt = float(tm[0]) / 1000
        if tt < 0.999:
            p = ps[0]
            rec["model"], rec["cond"][p] = model, (y[:1], mask[:1])
            with torch.no_grad():
                rec["traj"][(p, tt)] = feats(model, x[:1], tm[:1], y[:1], mask[:1])[0].half().cpu()
                x0 = disp(reals[p])
                xt = (1 - tt) * x0 + tt * torch.randn(x0.shape, generator=g, device="cuda")
                rec["real"][(p, tt)] = feats(model, xt, tm[:1], y[:1], mask[:1])[0].half().cpu()
        return v if guide is None else guide(model, x, tm, y, mask, v)

    res, _ = draw.generate(d, lora, f"{out}/prompts.json", out, hook)
    ts = sorted({k[1] for k in rec["traj"]}, reverse=True)
    fwd = {}
    with torch.no_grad():
        for p, a in enumerate(res["pal"]):
            x0 = disp(torch.from_numpy(np.asarray(a)[..., :3].copy()).permute(2, 0, 1).float()[None] / 127.5 - 1)
            y, m = rec["cond"][p]
            for tt in ts:
                xt = (1 - tt) * x0 + tt * torch.randn(x0.shape, generator=g, device="cuda")
                fwd[(p, tt)] = feats(rec["model"], xt, torch.full((1,), tt * 1000, device="cuda"), y, m)[0].half().cpu()
        # the caption's real under the next caption: a head with only image fakes is caption-agnostic, and fwd at
        # strength 16 cost R@1 0.375 -> 0.250. Reed et al.'s matching-aware discriminator (arXiv 1605.05396) calls a
        # real with the wrong text fake (its loss halves the weight between wrong-text and generated; class_weight here
        # pools them, so they weigh by count), and the head's gradient also points at the caption.
        mis = {}
        for p in range(len(rows)):
            y, m = rec["cond"][(p + 1) % len(rows)]
            x0 = disp(reals[p])
            for tt in ts:
                xt = (1 - tt) * x0 + tt * torch.randn(x0.shape, generator=g, device="cuda")
                mis[(p, tt)] = feats(rec["model"], xt, torch.full((1,), tt * 1000, device="cuda"), y, m)[0].half().cpu()
    st = {k: np.stack([np.stack([v[(p, tt)].numpy() for p in range(len(rows))]) for tt in ts])
          for k, v in (("traj", rec["traj"]), ("real", rec["real"]), ("fwd", fwd), ("mis", mis))}
    np.savez(f"{out}/feats.npz", t=np.array(ts), **st)


def report(out, prev=()):
    """-> per-step AUCs, and the two head files."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    from pad import util
    from pad.gen.dg import fit
    zs = [np.load(f"{o}/feats.npz") for o in (*prev, out)]
    ts = zs[-1]["t"]
    assert all(np.allclose(z["t"], ts) for z in zs), "rounds drawn on different solver grids"
    R, T, W = (np.concatenate([z[k] for z in zs], 1).astype(np.float32) for k in ("real", "traj", "fwd"))
    n0 = zs[-1]["real"].shape[1]
    grp = np.tile(np.arange(n0), len(zs))  # every round draws the same captions: fold by caption
    ms = [z["mis"] for z in zs if "mis" in z.files]  # rounds before the mismatched captions have none
    M = np.concatenate(ms, 1).astype(np.float32) if ms else W[:, :0]
    gm = np.tile(np.arange(n0), len(ms))
    n = R.shape[1]

    def score(h, X):
        mu, sd, w, b = h
        return ((X - mu) / sd) @ w + b

    # traj: real vs the sampler's states. fwd: real vs finished fakes re-noised and reals under the wrong caption.
    kinds = {"traj": (T, grp), "fwd": (np.concatenate([W, M], 1), np.r_[grp, gm])}
    heads = {"traj": [], "fwd": []}
    print("  t     real/traj         real/fwd+mis      fwd-head on traj   fwd-head real/mis   (5-fold by caption, 95% CI)")
    for i, tt in enumerate(ts):
        cv, labs, low, line = {}, {}, {}, f"{tt:.3f}"
        for kind, (F, gf) in kinds.items():
            X, lab, g = np.r_[R[i], F[i]], np.r_[np.ones(n), np.zeros(F.shape[1])], np.r_[grp, gf]
            s, sx = np.zeros(len(X)), np.zeros(n)
            for tr, te in GroupKFold(5).split(X, groups=g):
                h = fit(X[tr], lab[tr])
                s[te] = score(h, X[te])
                if kind == "fwd":
                    ti = np.isin(grp, np.unique(g[te]))
                    sx[ti] = score(h, T[i, ti])
            cv[kind], labs[kind] = s, lab
            if kind == "fwd":
                cv["x"], labs["x"] = np.r_[s[:n], sx], np.r_[np.ones(n), np.zeros(n)]
                if M.shape[1]:
                    cv["m"], labs["m"] = np.r_[s[:n], s[-M.shape[1]:]], np.r_[np.ones(n), np.zeros(M.shape[1])]
        for kind in ("traj", "fwd", "x", "m"):
            if kind in cv:
                lo, hi = util.boot(roc_auc_score, labs[kind], cv[kind])
                low[kind] = lo
                line += f"  {roc_auc_score(labs[kind], cv[kind]):.3f} [{lo:.3f}, {hi:.3f}]"
        for kind, (F, _) in kinds.items():
            # 128 rows in 10,240 dimensions separate perfectly, so a head's own logit is overconfident at every t and
            # pure noise where nothing differs (t near 1, where Guide multiplies it by t/(1-t) ~ 100). DG's theorem
            # needs the logit to be the log density ratio, so each head is Platt-scaled on its out-of-fold scores: a
            # step whose folds cannot tell real from fake gets a slope near 0 and moves nothing,
            # and a head whose out-of-fold AUC interval reaches 0.5 is switched off, not trusted at a small scale.
            a = LogisticRegression().fit(cv[kind][:, None], labs[kind])
            k = a.coef_[0, 0] if low[kind] > 0.5 else 0.0
            mu, sd, w, b = fit(np.r_[R[i], F[i]], labs[kind])
            heads[kind].append((mu, sd, w * k, b * k))
            line += f"  {kind} slope {k:.3f}"
        print(line, flush=True)
    for kind, hs in heads.items():
        torch.save({"t": ts.tolist(), "b": torch.tensor([h[3] for h in hs]),
                    **{k: torch.from_numpy(np.stack([h[j] for h in hs])) for j, k in enumerate(("mu", "sd", "w"))}},
                   f"{out}/dg_{kind}.pt")
    print(f"heads: {out}/dg_traj.pt, {out}/dg_fwd.pt")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("lora")
    ap.add_argument("out", nargs="?")
    ap.add_argument("n", nargs="?", type=int, default=128)
    ap.add_argument("--fit", action="store_true", help="LORA is OUT: refit from its feats.npz on the CPU")
    ap.add_argument("--guide", help="a head file to draw this round under")
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--prev", default="", help="comma-separated earlier rounds' OUTs, whose fakes join this fit")
    a = ap.parse_args()
    prev = [q for q in a.prev.split(",") if q]
    if a.fit:
        report(a.lora, prev)
    else:
        from pad.gen.dg import Guide
        draw(a.lora, a.out, a.n, Guide(a.guide, a.w) if a.guide else None)
        report(a.out, prev)

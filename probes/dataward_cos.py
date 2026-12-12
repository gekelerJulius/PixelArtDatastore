"""todo/190: is a direction data-ward? Measured as alignment, with no finish and no judge.

probes/dataward_control.py showed that the step-and-refinish test is blind to absolute gain: real - rendition, the
direction that is data-ward by construction, gains -0.03 [-0.40, +0.37] at 8/255 once re-finished. So this asks
the question directly. On each of Turbo's SDEdit renditions of a scene128 real, take the cosine of a candidate
direction with real - rendition, over the whole image and separately for its 4x4 low-pass and the remainder. The
fine cosine is the one the wall is about: whether the part of a direction finer than 4x4 agrees with the fine part
of the data's own.

Candidates: O1's score difference and O3's noised-feature critic, each saved by its probe with
EVAL_DRAWS=<renditions> (dirs.pt), and the reward head's own input gradient computed here as the critic reference.
A random direction's cosine is about 1/sqrt(pixels), so ~0.005 at these sizes; its rows give the null.
  ./gpu-job.sh wardcos env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/dataward_cos.py"""
import json
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

SDE = os.environ.get("SDE", "scratchpad/iris_palsample/s128_turbo_sde/samples.npz")
DIRS = json.loads(os.environ["DIRS"]) if "DIRS" in os.environ else {"O1": "scratchpad/dataward_cos/o1/dirs.pt", "O3": "scratchpad/dataward_cos/o3/dirs.pt"}


from pad.gen.evaluate import SCALES, bands, cos, lp  # noqa: E402  the shared split, so the in-run `pull` reads alike


def lo4(d):
    return lp(d, 4)


def main():
    from pad.gen import reward
    reals = [r[1][..., :3] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    z = np.load(SDE, allow_pickle=True)
    ims = [np.asarray(a)[..., :3] for a in z["pal"]]
    caps = [p[0] if isinstance(p, list) else p for p in json.load(open("scratchpad/scene128_retr/prompts.json"))]

    def disp(a):
        return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 127.5 - 1

    dirs = {nm: torch.load(p) for nm, p in DIRS.items() if os.path.exists(p)}
    ids = sorted(next(iter(dirs.values()))) if dirs else list(range(0, 128, 4))
    E = torch.from_numpy(reward.text(caps))
    f = reward.Feats("cuda")
    h = reward._head()()
    h.load_state_dict(torch.load("scratchpad/eam_reward/head_fakes_sduo4h2.pt")["head"])
    h = h.cuda().requires_grad_(False)
    g = torch.Generator().manual_seed(0)
    rows, per = {}, {}
    for i in ids:
        o = disp(reals[i]) - disp(ims[i])
        x = disp(ims[i]).cuda().requires_grad_(True)
        s, d = f([x])
        gr, = torch.autograd.grad(h(s, d, E[i][None].cuda())[0], x)
        cands = {"head": gr.cpu(), "rand": torch.randn(o.shape, generator=g)}
        for nm, dd in dirs.items():
            cands.update({f"{nm} t{t}": v for t, v in dd[i].items()})
        ol, oh = lo4(o), o - lo4(o)
        for nm, v in cands.items():
            vl = lo4(v)
            rows.setdefault(nm, []).append((cos(v, o), cos(vl, ol), cos(v - vl, oh)))
            # per band: <v_k, o>, |v_k|^2, |o_k|^2 and the band Gram for the held-out reweighting below
            vb, ob = bands(v), bands(o)
            B = torch.stack([b.flatten() for b in vb]).double()
            per.setdefault(nm, []).append(dict(
                vo=(B @ o.flatten().double()).numpy(), G=(B @ B.T).numpy(), oo=float(o.pow(2).sum()),
                cb=[cos(a, b) for a, b in zip(vb, ob)], ev=[float(b.pow(2).sum()) for b in vb],
                eo=[float(b.pow(2).sum()) for b in ob]))
    print(f"cosine with real - rendition over {len(ids)} renditions, mean [bootstrap 95%]: all / 4x4 low-pass / finer")
    rng = np.random.default_rng(0)
    for nm, v in rows.items():
        a = np.array(v)
        ci = np.percentile([a[rng.integers(0, len(a), len(a))].mean(0) for _ in range(5000)], [2.5, 97.5], axis=0)
        print(f"{nm:8s} " + "   ".join(f"{a[:, j].mean():+.4f} [{ci[0, j]:+.4f}, {ci[1, j]:+.4f}]" for j in range(3)))
    # Can a fixed weight per band make a direction point at the data? Fit w on the even renditions by least squares
    # of o on the direction's bands (pooled over images), score the reweighted cosine on the odd ones.
    names = [f"<{SCALES[0]}"] + [f"{a}-{b}" for a, b in zip(SCALES, SCALES[1:])] + [f">{SCALES[-1]}"]
    print("\nper band (px): energy share of the direction | of the oracle | cosine with the oracle's band")
    print(" " * 9 + "".join(f"{n:>22s}" for n in names))
    for nm, ps in per.items():
        ev = np.array([p["ev"] for p in ps]); eo = np.array([p["eo"] for p in ps]); cb = np.array([p["cb"] for p in ps])
        sv, so = (ev / ev.sum(1, keepdims=True)).mean(0), (eo / eo.sum(1, keepdims=True)).mean(0)
        print(f"{nm:8s} " + "".join(f"{sv[k]:6.2f} {so[k]:5.2f} {cb[:, k].mean():+.3f}  " for k in range(len(names))))
    print("\nreweighted by band (w fit on even renditions, cosine on odd): raw -> reweighted, weights normalised to max 1")
    for nm, ps in per.items():
        fit, te = ps[0::2], ps[1::2]
        w = np.linalg.lstsq(sum(p["G"] for p in fit), sum(p["vo"] for p in fit), rcond=None)[0]

        def c(p, w):
            return float(w @ p["vo"] / np.sqrt(max(w @ p["G"] @ w, 1e-30) * p["oo"]))
        raw = np.array([c(p, np.ones(len(w))) for p in te]); rw = np.array([c(p, w) for p in te])
        dlt = rw - raw
        ci = np.percentile([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(5000)], [2.5, 97.5])
        print(f"{nm:8s} {raw.mean():+.4f} -> {rw.mean():+.4f}  (diff {dlt.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}])"
              f"  w {np.round(w / np.abs(w).max(), 2).tolist()}")
    json.dump(rows, open(os.environ.get("ROWS", "scratchpad/dataward_cos/rows.json"), "w"))
    print("COS DONE")


if __name__ == "__main__":
    main()

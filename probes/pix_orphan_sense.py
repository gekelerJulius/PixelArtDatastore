"""Can DUO's pixel critic see orphan pixels, and does its pull on the generator say to remove them? (owner, 2026-10-30:
orphans - 0.12-0.14 of the rollout's pixels against the reals' 0.06 - are the tell left once the rest is matched, so
the critic has to flag them easily and its gradient has to point at them.) On CPU, the critic from DUO's last.pt:

    inject   real 64 px crops (<= 64 colours, so exact) against the same crops with orphans added at a rate: each
             picked pixel takes the colour of a pixel 2-4 px away that differs from all four neighbours. Paired AUC
             and the mean logit drop - does the critic score a crop less real for orphans alone?
    remove   the hourly bench's fakes against the same crops with each orphan set to its neighbours' commonest colour
             - is removing them worth logit on the fakes it is actually judging?
    grad     on the fakes, the generator's term softplus(-logit)'s gradient: mean |grad| on orphan pixels over the rest,
             and the share of orphans whose descent step points toward their neighbours' colour (cos > 0).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python probes/pix_orphan_sense.py
"""
import os
import pickle

import numpy as np

CK = os.environ.get("CK", "scratchpad/iris_scene_k2_duo/last.pt")
FAKES = os.environ.get("FAKES", "scratchpad/iris_palsample/s128_duo_3h_retr_c3s6/samples.npz")
NET, C, N = os.environ.get("PIX_NET", "resnet18.tv_in1k"), 64, int(os.environ.get("N", "256"))


def orphan_mask(a):
    """(h, w, 3) uint8 -> bool (h, w): unlike all four neighbours on exact colours, edge pixels replicated (as
    iris_caption.orphans)"""
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge").astype(int)
    d = lambda b: np.abs(b - a).max(-1) > 0  # noqa: E731
    return d(p[:-2, 1:-1]) & d(p[2:, 1:-1]) & d(p[1:-1, :-2]) & d(p[1:-1, 2:])


def inject(a, rate, rng):
    a = a.copy()
    h, w = a.shape[:2]
    for y, x in zip(rng.integers(1, h - 1, int(rate * h * w)), rng.integers(1, w - 1, int(rate * h * w))):
        nb = {tuple(a[y + dy, x + dx]) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        for _ in range(20):
            dy, dx = rng.integers(-4, 5, 2)
            if max(abs(dy), abs(dx)) >= 2 and 0 <= y + dy < h and 0 <= x + dx < w and tuple(a[y + dy, x + dx]) not in nb:
                a[y, x] = a[y + dy, x + dx]
                break
    return a


def remove(a):
    a = a.copy()
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    for y, x in zip(*np.nonzero(orphan_mask(a))):
        nb = [tuple(p[y + 1 + dy, x + 1 + dx]) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        a[y, x] = max(set(nb), key=nb.count)
    return a


def crops(arrs, rng, n):
    out = []
    while len(out) < n:
        a = arrs[rng.integers(len(arrs))]
        if min(a.shape[:2]) < C:
            continue
        y, x = rng.integers(a.shape[0] - C + 1), rng.integers(a.shape[1] - C + 1)
        out.append(np.ascontiguousarray(a[y:y + C, x:x + C, :3]))
    return out


def main():
    import torch
    from sklearn.metrics import roc_auc_score

    from pad import util
    from probes.iris_caption import Up4
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    m = Up4(NET)
    sd = torch.load(CK, map_location="cpu", weights_only=False)["disc"]
    m.load_state_dict({k[4:]: v.float() for k, v in sd.items() if k.startswith("pix.")})
    m.eval()
    del sd
    t = lambda qs: torch.from_numpy(np.stack(qs)).permute(0, 3, 1, 2).float() / 127.5 - 1  # noqa: E731

    def logit(qs):
        with torch.no_grad():
            return torch.cat([m(t(qs[s:s + 32]))[:, 0] for s in range(0, len(qs), 32)]).numpy()

    def paired(a, b, name):
        la, lb = logit(a), logit(b)
        d = la - lb
        lo, hi = np.percentile([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(1000)], (2.5, 97.5))
        print(f"{name}: logit {la.mean():+.3f} -> {lb.mean():+.3f}, drop {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], "
              f"AUC {roc_auc_score([1] * len(la) + [0] * len(lb), np.r_[la, lb]):.3f}, "
              f"paired share lower {(d > 0).mean():.3f}", flush=True)
        return la, lb

    rng = np.random.default_rng(0)
    reals = [r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    reals = [a for a in reals if len(np.unique(a[..., :3].reshape(-1, 3), axis=0)) <= 64]
    rc = crops(reals, rng, N)
    print(f"{len(reals)} reals <= 64 colours, {N} crops, orphan share {np.mean([orphan_mask(q).mean() for q in rc]):.3f}")
    for rate in (0.03, 0.07):
        ic = [inject(q, rate, rng) for q in rc]
        print(f"  inject {rate}: orphan share now {np.mean([orphan_mask(q).mean() for q in ic]):.3f}")
        paired(rc, ic, f"inject {rate}")

    z = np.load(FAKES, allow_pickle=True)
    key = next(k for k in z.files if k not in ("jobs", "cfg", "resid"))
    fakes = [np.asarray(a)[..., :3].astype(np.uint8) for a in z[key]]
    fc = crops(fakes, rng, N)
    clean = [remove(q) for q in fc]
    print(f"fakes ({key}): orphan share {np.mean([orphan_mask(q).mean() for q in fc]):.3f} -> "
          f"{np.mean([orphan_mask(q).mean() for q in clean]):.3f} after remove")
    lr_ = logit(rc)
    lf, _ = paired(clean, fc, "remove (clean vs as drawn)")
    print(f"  for scale: reals {lr_.mean():+.3f}, real-vs-fake AUC "
          f"{roc_auc_score([1] * len(lr_) + [0] * len(lf), np.r_[lr_, logit(fc)]):.3f}")

    ratio, toward, k = [], 0, 0
    for q, cq in zip(fc, clean):
        om = orphan_mask(q)
        if not om.any() or om.all():
            continue
        x = t([q]).requires_grad_(True)
        torch.nn.functional.softplus(-m(x)).sum().backward()
        g = x.grad[0].permute(1, 2, 0).numpy()
        mag = np.abs(g).sum(-1)
        ratio.append(mag[om].mean() / mag[~om].mean())
        step = -g[om]  # descent on the generator's term
        fix = (cq[om].astype(float) - q[om].astype(float))
        cos = (step * fix).sum(-1) / (np.linalg.norm(step, axis=-1) * np.linalg.norm(fix, axis=-1) + 1e-12)
        toward += int((cos > 0).sum())
        k += int(om.sum())
    lo, hi = util.ci(toward, k)
    print(f"grad: |grad| on orphans / rest, median over crops {np.median(ratio):.2f} (p25 {np.percentile(ratio, 25):.2f}); "
          f"descent points toward the neighbours' colour on {toward / k:.3f} [{lo:.3f}, {hi:.3f}] of {k} orphans")


if __name__ == "__main__":
    main()

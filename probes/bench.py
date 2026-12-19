"""Every number scratchpad/score_d128.sh printed, from one process, into DIR/score.json.

score_d128 ran five probes, each reloading torch, the bench and the reals' vectors from the database;
critic_why retrained the same five-fold CNN c2st.py had just trained, and prdc_check redrew its
20-draw real-vs-real floor, which only depends on the bench, for every arm. Here the CNN trains once
(its scores feed both the AUC and the named stats' rho) and the bench's database reads land in
BENCH/bench_cache.npz once - which also freezes the bench: a real retired since stays in it. Each
number is computed on the inputs its probe built (the same reals in the same order), so they match the
old printouts; the rho column of the named stats now reads c2st.py's CNN, not critic_why's re-run.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/bench.py DIR [ARM]          # scores DIR/samples.npz
    .venv/bin/python probes/bench.py --table DIR...         # one row per scored DIR, the first is the baseline
    .venv/bin/python probes/bench.py --diff BASE DIR...     # paired bootstrap of each DIR's AUCs minus BASE's

Compare arms on `pixel_ens` and `--diff`, not on `pixel` and overlapping intervals (§ 14kk): the CNN's own seed
moved one arm's pixel 0.515 -> 0.582 on identical samples, and an interval over images leaves that out. Arms drawn
on one bench share each job's prompt and noise, so resampling jobs jointly cancels what the two have in common.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/drawn128")
CRITIC_SEEDS = int(os.environ.get("CRITIC_SEEDS", "5"))  # pixel_ens: ~25 s of CPU a seed


def cache():
    """The bench's side of every test, read from the database once."""
    path = f"{BENCH}/bench_cache.npz"
    if os.path.exists(path):
        return dict(np.load(path))
    from prdc import compute_prdc

    from pad import db, dupes, embed
    from probes import iris_caption as ic
    from probes import prdc_check
    want = json.loads(Path(f"{BENCH}/real_ids.json").read_text())
    conn = db.connect()
    w = f"image_id IN ({','.join(map(str, want))})"
    _, sv = dupes.vectors(conn, device="cpu", where=w)  # c2st --siglip's reals: live, database order
    ids, V = dupes.vectors(conn, device="cpu", where=w, live=False)
    at = {int(i): k for k, i in enumerate(ids)}
    caps = [p[0].split("\n\n")[0] for p in json.loads(Path(f"{BENCH}/prompts.json").read_text())]
    with open(ic.DATA, "rb") as fh:
        pool = sorted({i for i, _, _ in pickle.load(fh)} - set(want))
    rng = np.random.default_rng(0)  # prdc_check's draw, so its floor is the one it printed
    pick = [int(i) for i in rng.choice(pool, prdc_check.REF_N + prdc_check.DRAWS * len(want), replace=False)]
    ref, other = pick[:prdc_check.REF_N], pick[prdc_check.REF_N:]
    pids, P = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, want + pick))})", live=False)
    pat = {int(i): k for k, i in enumerate(pids)}
    P = P.float().numpy()
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    R = P[[pat[i] for i in ref if i in pat]]
    n = len(want)
    floor = [compute_prdc(R, P[[pat[i] for i in other[d * n:(d + 1) * n] if i in pat]], nearest_k=prdc_check.K)
             for d in range(prdc_check.DRAWS)]
    c = {"sv": sv.float().numpy(), "R": V.float().numpy()[[at[i] for i in want]],
         "T": embed.query_text(caps, model_name="pixel_nouns"), "prdc_ref": R,
         "prdc_bench": P[[pat[i] for i in want]],
         "floor": np.array([[f[k] for k in ("precision", "recall", "density", "coverage")] for f in floor])}
    np.savez(path, **c)
    return c


def taste():
    """The owner's 1-5 taste model (pad.pref's weighted ridge), fitted once and frozen in the bench dir: refitting as
    cards arrive would move every arm's score, and this is a yardstick across checkpoints. It watches for draws
    scoring above their reals - the "too good to be real" side the critics would push back on (TODO 184)."""
    path = f"{BENCH}/pref_model.pkl"
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    from pad import db, medium, pref
    X, y, _, _ = pref.data(db.connect())
    t = {"mdl": pref.model().fit(X, y, ridgecv__sample_weight=pref.weights(y)),
         "text": np.asarray(medium.load(sorted(medium.models())[-1])["text"], dtype=np.float32)}
    with open(path, "wb") as fh:
        pickle.dump(t, fh)
    return t


def taste_dir(t):
    """The frozen taste model as one direction and offset on the unit SigLIP vector: StandardScaler then ridge on
    [v @ text.T, v] is linear in v, so a training loss can carry it without sklearn."""
    sc, r = t["mdl"].named_steps["standardscaler"], t["mdl"].named_steps["ridgecv"]
    a = r.coef_ / sc.scale_
    k = len(t["text"])
    return (t["text"].T @ a[:k] + a[k:]).astype(np.float32), float(r.intercept_ - a @ sc.mean_)


def fake_vecs(d, arm, imgs):
    # keyed by the pixels as well as the name: plan_prompts' corpus picks were replaced by pool picks under the
    # same directory, and a name-only cache would have scored the new reals with the old reals' vectors
    import hashlib
    key = hashlib.sha1(b"".join(np.ascontiguousarray(a[..., :3]).tobytes() for a in imgs)).hexdigest()
    if os.path.exists(f"{d}/vecs.npz"):
        z = np.load(f"{d}/vecs.npz")
        if arm in z.files and (f"{arm}__key" not in z.files or str(z[f"{arm}__key"]) == key):
            return z[arm].astype(np.float32)
    from PIL import Image

    from pad import embed
    paths = [f"{d}/{arm}_{j:03d}.png" for j in range(len(imgs))]
    for p, a in zip(paths, imgs):
        Image.fromarray(a[..., :3]).save(p)
    V = embed.images(paths).astype(np.float32)
    old = dict(np.load(f"{d}/vecs.npz")) if os.path.exists(f"{d}/vecs.npz") else {}
    np.savez(f"{d}/vecs.npz", **{**old, arm: V, f"{arm}__key": key})
    return V


def score(d, arm=None):
    import torch
    from prdc import compute_prdc
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from pad import util
    from probes import c2st, critic_why, prdc_check, prompt_follow
    from probes.iris_caption import style
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    z = np.load(f"{d}/samples.npz", allow_pickle=True)
    arm = arm or next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
    fake = list(z[arm])
    # every draw is made at its prompt's real size, so sizes name the bench that drew it: palgate's scene128
    # arms were scored against drawn128's reals (one image shared) because BENCH was left at its default
    sizes = [tuple(p[1:3]) for p in json.loads(Path(f"{BENCH}/prompts.json").read_text())]
    jobs = z["jobs"][:, 0] if "jobs" in z.files else range(len(fake))
    off = sum(tuple(im.shape[:2]) != sizes[j] for im, j in zip(fake, jobs))
    assert off == 0, f"{off}/{len(fake)} draws are not at {BENCH}'s sizes: set BENCH to the bench that drew {d}"
    want = json.loads(Path(f"{BENCH}/real_ids.json").read_text())
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        rows = pickle.load(fh)
    c = cache()
    out = {"dir": d, "arm": arm, "bench": BENCH, "n": len(fake)}
    if "cfg" in z.files:  # the sampler's settings, so a row says what drew it
        out["cfg"] = json.loads(str(z["cfg"]))

    def ci(lab, s):
        return [round(float(roc_auc_score(lab, s)), 4), *(round(float(v), 4) for v in util.boot(roc_auc_score, lab, s))]

    # pixel: c2st.py's reals are data.pkl's rows in file order
    keep = set(want)
    _, cnn, lab = c2st.auc(fake, [r[1] for r in rows if r[0] in keep])
    out["pixel"] = ci(lab, cnn)
    print(f"pixel {out['pixel']}", flush=True)
    reals = [r[1] for r in rows if r[0] in keep]
    ens = np.mean([cnn] + [c2st.auc(fake, reals, seed=k)[1] for k in range(1, CRITIC_SEEDS)], 0)
    out["pixel_ens"] = ci(lab, ens)

    F = fake_vecs(d, arm, fake)
    X, lab_s = np.concatenate([F, c["sv"]]), np.r_[np.ones(len(F)), np.zeros(len(c["sv"]))]
    s = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), X, lab_s,
                          cv=StratifiedKFold(c2st.FOLDS, shuffle=True, random_state=0), method="decision_function")
    out["siglip"] = ci(lab_s, s)
    from probes import semgap  # the siglip probe saturates at 0.996-1.000 for every student arm; KID does not
    out["kid"] = round(float(semgap.kid(semgap.unit(F), semgap.unit(c["prdc_ref"]))), 4)

    # prompt following and style, as prompt_follow.py
    T, R = c["T"], c["R"]
    Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
    fr, cf, cr = prompt_follow.ranks(Fn, T), (Fn * T).sum(1), (R * T).sum(1)
    with open(f"{BENCH}/style.pkl", "rb") as fh:
        got = pickle.load(fh)
    rs = np.array([got[i] for i in want])
    st = np.array([style(im) for im in fake])
    out["R@1"], out["R@5"] = float(np.mean(fr == 1)), float(np.mean(fr <= 5))
    out["cos_gap"] = [float(np.mean(cf - cr)), *map(float, util.boot(lambda v: v.mean(), cf - cr))]
    tm = taste()
    from pad import medium
    pf, pr = (np.clip(tm["mdl"].predict(medium._x(tm, x)), 1, 5) for x in (F, R))
    out["pref"] = [float(pf.mean()), float(pr.mean()), *map(float, util.boot(lambda v: v.mean(), pf - pr))]
    out["style_rho"] = {k: float(spearmanr(st[:, j], rs[:, j])[0]) for k, j in prompt_follow.STYLE.items()}

    # named stats, as critic_why.py: reals in real_ids order
    by = {i: im for i, im, _ in rows}
    real = [by[i] for i in want]
    Xs = np.array([critic_why.stats(im) for im in fake + real])
    lab_n = np.r_[np.ones(len(fake)), np.zeros(len(real))]
    sn = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), Xs, lab_n,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    out["named"] = ci(lab_n, sn)
    # named and R@1 per job too, so --diff pairs the pixel statistics and prompt following beside the critics
    np.savez(f"{d}/scores.npz", pixel=ens, pixel_lab=lab, siglip=s, siglip_lab=lab_s, named=sn, named_lab=lab_n, r1=fr == 1,
             jobs=z["jobs"] if "jobs" in z.files else np.c_[np.arange(len(fake)), np.zeros(len(fake), int)])
    order = {i: k for k, i in enumerate(r[0] for r in rows if r[0] in keep)}
    cnn_n = np.r_[cnn[:len(fake)], cnn[len(fake):][[order[i] for i in want]]]
    nf = len(fake)
    out["stats"] = {name: {"fake": float(np.median(Xs[:nf, k])), "real": float(np.median(Xs[nf:, k])),
                           "auc": float(roc_auc_score(lab_n, Xs[:, k])), "rho_cnn": float(spearmanr(Xs[:, k], cnn_n)[0])}
                    for k, name in enumerate(critic_why.STATS)}
    critic_why.sheet([fake[i] for i in np.argsort(-cnn[:nf])[:8]], f"{d}/critic_surest_fake_{arm}.png")

    out["prdc"] = {k: float(v) for k, v in compute_prdc(c["prdc_ref"], Fn, nearest_k=prdc_check.K).items()}
    out["prdc_reals"] = {k: float(v) for k, v in compute_prdc(c["prdc_ref"], c["prdc_bench"], nearest_k=prdc_check.K).items()}
    fl = c["floor"]
    out["prdc_floor"] = {k: [float(fl[:, j].mean()), float(np.percentile(fl[:, j], 5)), float(np.percentile(fl[:, j], 95))]
                         for j, k in enumerate(("precision", "recall", "density", "coverage"))}
    with open(f"{d}/score.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(row(out), flush=True)
    return out


COLS = ("pixel", "siglip", "kid", "named", "recall", "precision", "R@1", "dither", "pref-real")


def row(s):
    v = [s["pixel"][0], s["siglip"][0], s.get("kid", float("nan")), s["named"][0], s["prdc"]["recall"], s["prdc"]["precision"], s["R@1"],
         s["style_rho"]["dither"], s["pref"][0] - s["pref"][1] if "pref" in s else float("nan")]
    return f"{os.path.basename(s['dir'].rstrip('/')):28s} " + " ".join(f"{x:9.3f}" for x in v)


def paired_delta(sa, la, sb, lb, n=2000, seed=0):
    """AUC(b) - AUC(a) and its 95% bootstrap interval. Each side is (scores, labels) with fakes (label 1) in one
    job order shared by both, reals in one order shared by both: fakes and reals are resampled apart (each class
    keeps its count) and the same draw indexes both arms."""
    from sklearn.metrics import roc_auc_score

    def auc(s, lab, f, r):
        return roc_auc_score(np.r_[np.ones(len(f)), np.zeros(len(r))], np.r_[s[lab == 1][f], s[lab == 0][r]])
    nf, nr = int((la == 1).sum()), int((la == 0).sum())
    assert (nf, nr) == ((lb == 1).sum(), (lb == 0).sum()), "the two arms are not scored on one bench"
    rng = np.random.default_rng(seed)
    allf, allr = np.arange(nf), np.arange(nr)
    got = []
    for _ in range(n):
        f, r = rng.integers(0, nf, nf), rng.integers(0, nr, nr)
        got.append(auc(sb, lb, f, r) - auc(sa, la, f, r))
    return auc(sb, lb, allf, allr) - auc(sa, la, allf, allr), *np.quantile(got, [0.025, 0.975])


def diff(base, dirs):
    from probes import semgap
    a = np.load(f"{base}/scores.npz")
    c = cache()
    ref, T = semgap.unit(c["prdc_ref"]), semgap.unit(c["T"])

    def vecs(d):
        with open(f"{d}/score.json") as fh:
            return semgap.unit(np.load(f"{d}/vecs.npz")[json.load(fh)["arm"]])
    from pad import util
    print(f"{'vs ' + os.path.basename(base.rstrip('/')):28s} " + " ".join(f"{'d ' + k:>26s}" for k in ("pixel_ens", "siglip", "kid", "named", "R@1", "cos")))
    for d in dirs:
        b = np.load(f"{d}/scores.npz")
        # pairs by prompt; a reseed of one arm (same prompts, other noise) is the null every gap is read against
        assert (a["jobs"][:, 0] == b["jobs"][:, 0]).all(), f"{d}: different prompts, so nothing pairs"
        cells = [paired_delta(a[k], a[f"{k}_lab"], b[k], b[f"{k}_lab"]) for k in ("pixel", "siglip")]
        cells.append(semgap.paired(vecs(base), vecs(d), ref))
        nan = (float("nan"),) * 3  # an arm scored before 2026-10-26 saved neither
        cells.append(paired_delta(a["named"], a["named_lab"], b["named"], b["named_lab"]) if "named" in a and "named" in b else nan)
        if "r1" in a and "r1" in b:
            dr = b["r1"].astype(float) - a["r1"].astype(float)
            cells.append((dr.mean(), *util.boot(lambda v: v.mean(), dr)))
        else:
            cells.append(nan)
        # R@1's interval is +-0.09 on 128 prompts, too coarse to bound a tie; the image's cosine to its own prompt's
        # text vector is continuous, and was +-0.005 where R@1 could not tell the 4B encoder from the 0.6B (2026-10-27)
        dc = ((vecs(d) - vecs(base)) * T).sum(1)
        cells.append((dc.mean(), *util.boot(lambda v: v.mean(), dc)))
        print(f"{os.path.basename(d.rstrip('/')):28s} " + " ".join(f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]".rjust(26) for v, lo, hi in cells))


def table(dirs):
    print(f"{'':28s} " + " ".join(f"{c:>9s}" for c in COLS))
    for d in dirs:
        with open(f"{d}/score.json") as fh:
            print(row(json.load(fh)))


if __name__ == "__main__":
    if sys.argv[1] == "--table":
        table(sys.argv[2:])
    elif sys.argv[1] == "--diff":
        diff(sys.argv[2], sys.argv[3:])
    else:
        score(*sys.argv[1:3])

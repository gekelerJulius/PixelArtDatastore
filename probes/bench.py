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
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/drawn128")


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


def fake_vecs(d, arm, imgs):
    if os.path.exists(f"{d}/vecs.npz") and arm in np.load(f"{d}/vecs.npz").files:
        return np.load(f"{d}/vecs.npz")[arm].astype(np.float32)
    from PIL import Image

    from pad import embed
    paths = [f"{d}/{arm}_{j:03d}.png" for j in range(len(imgs))]
    for p, a in zip(paths, imgs):
        Image.fromarray(a[..., :3]).save(p)
    V = embed.images(paths).astype(np.float32)
    old = dict(np.load(f"{d}/vecs.npz")) if os.path.exists(f"{d}/vecs.npz") else {}
    np.savez(f"{d}/vecs.npz", **old, **{arm: V})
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
    arm = arm or next(k for k in z.files if k not in ("jobs", "cfg", "resid"))
    fake = list(z[arm])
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

    F = fake_vecs(d, arm, fake)
    X, lab_s = np.concatenate([F, c["sv"]]), np.r_[np.ones(len(F)), np.zeros(len(c["sv"]))]
    s = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), X, lab_s,
                          cv=StratifiedKFold(c2st.FOLDS, shuffle=True, random_state=0), method="decision_function")
    out["siglip"] = ci(lab_s, s)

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
    out["style_rho"] = {k: float(spearmanr(st[:, j], rs[:, j])[0]) for k, j in prompt_follow.STYLE.items()}

    # named stats, as critic_why.py: reals in real_ids order
    by = {i: im for i, im, _ in rows}
    real = [by[i] for i in want]
    Xs = np.array([critic_why.stats(im) for im in fake + real])
    lab_n = np.r_[np.ones(len(fake)), np.zeros(len(real))]
    sn = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), Xs, lab_n,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    out["named"] = ci(lab_n, sn)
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


COLS = ("pixel", "siglip", "named", "recall", "precision", "R@1", "dither")


def row(s):
    v = [s["pixel"][0], s["siglip"][0], s["named"][0], s["prdc"]["recall"], s["prdc"]["precision"], s["R@1"],
         s["style_rho"]["dither"]]
    return f"{os.path.basename(s['dir'].rstrip('/')):28s} " + " ".join(f"{x:9.3f}" for x in v)


def table(dirs):
    print(f"{'':28s} " + " ".join(f"{c:>9s}" for c in COLS))
    for d in dirs:
        with open(f"{d}/score.json") as fh:
            print(row(json.load(fh)))


if __name__ == "__main__":
    if sys.argv[1] == "--table":
        table(sys.argv[2:])
    else:
        score(*sys.argv[1:3])

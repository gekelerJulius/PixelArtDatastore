"""Entry 51: one model for every per-image judgement, on stored SigLIP2.

Seven tasks a person answered per image - reject, pixel art, kind, and the four
SEEN attributes - each scored on its own head's protocol, paired against that
head:

* base  - today's head: suspects' LightGBM over [scalars, vector]; medium's
          LightGBM and logistic over [prompt cosines, vector]; facets' logistic
          probe over the vector. `dither` also gets its `stats.dither` cut and
          `edges` its within-source majority, which are what those two ship.
* lgbm  - LightGBM per task over [scalars, prompt cosines, vector], so `stack`'s
          gain over it is the other tasks' and not the wider features';
* stack - the same plus every *other* task's out-of-fold prediction (arm a);
* solo  - an MLP over the same features and this task's labels alone;
* mlp   - the same trunk with a head per task, loss masked where a task has no
          label (arm b). `mlp` against `solo` is the correlation gain.

Protocols (TODO entry 51): reject on `probes/suspects_search.py`'s folds - the
uniform cards, near-copies of the test side out of training - AUC on cards
whose answers agree, and log loss; pixel art and kind on shape families
(`medium.evaluate`); the SEEN four on variant families, strict and lenient
(`facets.agree`). Three seeds each, a paired bootstrap per seed, averaged.

A test image leaves *every* task's training side, with its families and its
near-copies: `medium.labels` reads the suspects keeps, so an image's pixel label
is its reject answer by another name.

    ./gpu-job.sh multitask env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.multitask
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from pad import db as dbmod
from pad import facets, medium, outliers, suspects
from probes import suspects_search as search

OUT = dbmod.STORE / "multitask.json"
SEEDS = (0, 1, 2)
SEEN = ("outline", "viewpoint", "dither", "edges")
TASKS = ("reject", "pixel", "kind") + SEEN
BINARY = ("reject", "pixel")
DITHER_CUT = 0.0562     # § 14at's operating point, 0.761 [0.678, 0.838]
JOBS = 16


def device():
    import torch
    return os.environ.get("PAD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def load(db, extra=None, replace=False, only=None):
    """Every labelled image once, with its features and a label per task it has.

    `extra` names an npz in the store (ids, D) whose vectors join F and Z beside
    SigLIP2's: entry 52 reads its representations against this arm on the same
    folds. A row it lacks is NaN to the boosters and 0 - the mean - to the MLP.
    With `replace` the vectors stand in for SigLIP2's instead, prompt cosines
    included, while the folds and near-copy exclusion stay on SigLIP2 - entry
    37's question of every head at once, on the same test rows.

    `only` names an npz whose ids the rows are restricted to, before anything
    is drawn: `--extra` implies its own. Filling a missing row instead let the
    fill carry the label - two thirds of the reject positives had lost their
    files to `pad purge` and so had no vector (entry 98) - so an arm with a
    representation and the run without it are scored on the same rows or not
    at all."""
    t0 = time.time()
    X, y, ids, names = suspects._training(db)
    ns = len(names)
    lab = {"reject": dict(zip(map(int, ids), map(float, y)))}
    med = medium.labels(db)
    lab["pixel"] = {i: float(p) for i, (p, _) in med.items()}
    kinds = Counter(k for _, k in med.values() if k not in (None, medium.PIXEL))
    lab["kind"] = {i: k for i, (_, k) in med.items()
                   if k not in (None, medium.PIXEL) and kinds[k] >= medium.MIN_KIND}
    for a in SEEN:
        key = dict(db.execute("SELECT image_id, value FROM image_facts WHERE source = 'human'"
                              " AND attr = ? AND value <> ?", (a, facets.UNCLEAR)))
        c = Counter(key.values())
        lab[a] = {i: v for i, v in key.items() if c[v] >= 5}     # `facets._fit`'s floor
    vec = suspects.vectors(db, set().union(*lab.values()))
    U = np.array(sorted(i for i in set().union(*lab.values()) if i in vec))
    if only:
        U = U[np.isin(U, np.load(dbmod.STORE / only)["ids"])]
    row = {int(i): k for k, i in enumerate(U)}
    V = np.stack([vec[int(i)] for i in U]).astype(np.float32)
    print(f"  {len(U):,} labelled images with a vector ({time.time() - t0:.0f}s)", flush=True)

    # Scalars: the card's own snapshot where there is one, which is what the
    # reject head trains on; otherwise today's corpus z. A retired image with no
    # card has neither and stays NaN.
    # ponytail: a snapshot's z is relative to the pool on the day it was dealt,
    # a live row's to today's; recompute both from raw if the stack leans on them
    S = np.full((len(U), ns), np.nan, np.float32)
    for k, i in enumerate(ids):
        if int(i) in row:
            S[row[int(i)]] = X[k, :ns]
    card = set(map(int, ids))
    oids, _, z, zn, raw = outliers.scores(db)
    want = [k for k, i in enumerate(oids) if int(i) in row and int(i) not in card]
    near = suspects.nearest(db, suspects.freeze(db), oids[want])
    col = {n: j for j, n in enumerate(zn)}
    for k in want:
        i = int(oids[k])
        S[row[i]] = [z[k, col[n]] for n in names[:-2]] + [
            float(suspects._opaque(raw[k, col["area"]], raw[k, col["alpha_ratio"]])),
            near.get(i, (np.nan,))[0]]
    print(f"  scalars: {len(card & set(row)):,} from cards, {len(want):,} from the corpus,"
          f" {int(np.isnan(S).all(1).sum()):,} with none ({time.time() - t0:.0f}s)", flush=True)

    m = medium.load(medium.models()[-1])
    Vf = V
    if extra and replace:
        e = np.load(dbmod.STORE / extra)
        at = {int(i): k for k, i in enumerate(e["ids"])}
        assert all(int(i) in at for i in U), "--replace needs a vector for every row"
        Vf = e["D"][[at[int(i)] for i in U]].astype(np.float32)
        Vf /= np.linalg.norm(Vf, axis=1, keepdims=True)
    # an image-only tower (VISReg) has no text side to take the prompts to, so
    # the prompt cosines stay SigLIP2's and only the vector is replaced
    C = (Vf if Vf.shape[1] == m["text"].shape[1] else V) @ m["text"].T
    info = {r[0]: (r[1], r[2]) for r in db.execute("SELECT id, shape_sha, source FROM images WHERE id = ANY(?)",
                                                  (U.tolist(),))}
    # the variant family, through `membership` as `facets` reads it
    fam = dict(db.execute("SELECT m.image_id, m.group_id FROM membership m JOIN groups g"
                          " ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"))
    shape = np.array([(info.get(int(i)) or ("",))[0] or f"i{i}" for i in U])
    variant = np.array([f"v{fam[int(i)]}" if int(i) in fam else f"i{i}" for i in U])
    source = np.array([(info.get(int(i)) or ("", ""))[1] for i in U])
    dith = dict(db.execute("SELECT image_id, dither FROM image_stats WHERE image_id = ANY(?)", (U.tolist(),)))
    uni = np.isin(U, list(suspects._uniform(db)))

    rows = {t: np.array([row[i] for i in sorted(lab[t]) if i in row]) for t in TASKS}
    ys = {t: np.array([lab[t][int(U[r])] for r in rows[t]]) for t in TASKS}
    F = np.hstack([S, C, Vf])
    miss = np.isnan(S)
    Z = np.hstack([np.nan_to_num(S), miss[:, miss.any(0)], C, Vf])
    if extra and not replace:
        e = np.load(dbmod.STORE / extra)
        at = {int(i): k for k, i in enumerate(e["ids"])}
        D = np.full((len(U), e["D"].shape[1]), np.nan, np.float32)
        have = np.array([int(i) in at for i in U])
        D[have] = e["D"][[at[int(i)] for i in U[have]]]
        print(f"  {extra}: {int(have.sum()):,} of {len(U):,} rows", flush=True)
        F = np.hstack([F, D])
        Z = np.hstack([Z, np.nan_to_num(D)])
    Z = ((Z - Z.mean(0)) / (Z.std(0) + 1e-6)).astype(np.float32)
    return {"ids": U, "V": V, "Vf": Vf, "S": S, "C": C, "F": F, "Z": Z, "ns": ns, "uni": uni,
            "shape": shape, "variant": variant, "source": source,
            "dither": np.array([dith.get(int(i)) or 0.0 for i in U]),
            "rows": rows, "y": ys}


def folds(d, t, seed):
    """[(training rows, test rows)] as indices into d["ids"], on task t's protocol."""
    from sklearn.model_selection import StratifiedGroupKFold
    r, y = d["rows"][t], d["y"][t]
    if t == "reject":
        return [(r[tr], r[te]) for tr, te in
                search.folds(np.rint(2 * y).astype(int), d["uni"][r], seed, d["V"][r])]
    g = (d["shape"] if t in ("pixel", "kind") else d["variant"])[r]
    return [(r[tr], r[te]) for tr, te in
            StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(r, y, g)]


def exclude(d, test, dup=search.DUP):
    """Rows no task may train on while `test` is held out: the rows themselves,
    their shape and variant families, and anything at cosine >= dup to one."""
    import torch
    out = np.isin(d["shape"], d["shape"][test]) | np.isin(d["variant"], d["variant"][test])
    dev = device()
    V = torch.as_tensor(d["V"], device=dev)
    near = torch.zeros(len(V), dtype=torch.bool, device=dev)
    for k in range(0, len(test), 2048):
        near |= (V @ V[torch.as_tensor(test[k:k + 2048], device=dev)].T).max(1).values >= dup
    return out | near.cpu().numpy()


def gbm(t, X, y, w=None):
    import lightgbm as lgb
    p = {**suspects.LGBM, "n_jobs": JOBS}
    if t == "reject":           # soft label: suspects.fit's cross-entropy regressor
        return lgb.LGBMRegressor(**p, objective="cross_entropy").fit(X, y, sample_weight=w)
    return lgb.LGBMClassifier(**p, class_weight=None if t == "pixel" else "balanced").fit(X, y)


def out(t, m, X, proba=False):
    """P(yes) for a binary task; the label, or with `proba` the class columns."""
    if t == "reject":
        return m.predict(X)[:, None] if proba else m.predict(X)
    P = m.predict_proba(X)
    if t == "pixel":
        return P[:, 1:] if proba else P[:, 1]
    return P if proba else m.classes_[P.argmax(1)]


def weights(d, rows):
    return np.where(d["uni"][rows], suspects.UNIFORM_WEIGHT, 1.0)


def level1(d):
    """{task: out-of-fold class columns for every labelled image}, shape-family folds.

    ponytail: one global split, not one per protocol fold, so a training row's
    column may come from a fit that saw a test row's *other* task label; nest it
    per fold (x5 fits) if `stack` wins by less than its interval is wide."""
    from sklearn.model_selection import GroupKFold
    n, F = len(d["ids"]), d["F"]
    fold = np.empty(n, int)
    for k, (_, te) in enumerate(GroupKFold(5, shuffle=True, random_state=0).split(F, groups=d["shape"])):
        fold[te] = k
    cols = {}
    for t in TASKS:
        t0 = time.time()
        r, y = d["rows"][t], d["y"][t]
        width = 1 if t in BINARY else len(set(y))
        cols[t] = np.zeros((n, width), np.float32)
        for k in range(5):
            tr, te = fold[r] != k, np.flatnonzero(fold == k)
            m = gbm(t, F[r[tr]], y[tr], weights(d, r[tr]) if t == "reject" else None)
            cols[t][te] = out(t, m, F[te], proba=True)
        print(f"  level 1 {t}: {len(r):,} labels, {time.time() - t0:.0f}s", flush=True)
    return cols


def rule(d, t, tr, te):
    """What dither and edges ship today, scored on the same test rows."""
    if t == "dither":
        return np.where(d["dither"][te] >= DITHER_CUT, "dithered", "no dithering")
    y = dict(zip(d["rows"][t], d["y"][t]))
    maj = Counter(y[r] for r in tr).most_common(1)[0][0]
    by = {}
    for r in tr:
        by.setdefault(d["source"][r], Counter())[y[r]] += 1
    return np.array([by[d["source"][r]].most_common(1)[0][0] if d["source"][r] in by else maj
                     for r in te])


def base(d, t, tr, te):
    y = dict(zip(d["rows"][t], d["y"][t]))
    ytr = np.array([y[r] for r in tr])
    if t == "reject":
        X = np.hstack([d["S"], d["Vf"]])
        return out(t, gbm(t, X[tr], ytr, weights(d, tr)), X[te])
    CV = np.hstack([d["C"], d["Vf"]])
    if t == "pixel":
        return medium._pix_head().fit(CV[tr], ytr).predict_proba(CV[te])[:, 1]
    if t == "kind":
        return medium._kind_head().fit(CV[tr], ytr).predict(CV[te])
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                     {"logisticregression__C": facets.CGRID},
                     cv=StratifiedGroupKFold(4, shuffle=True, random_state=1))
    return m.fit(d["Vf"][tr], ytr, groups=d["variant"][tr]).predict(d["Vf"][te])


def mlp(d, t, nets, solo=False, steps=2000, batch=256, hidden=512, seed=0):
    """Task t's predictions for each net's test rows. One net per entry of
    `nets` - (own-task training rows, other-task rows allowed, test rows) -
    all trained at once as batched matmuls: fifteen 1,300 x 512 nets are a
    kernel launch each step, not fifteen."""
    import torch
    import torch.nn.functional as F
    dev = device()
    torch.manual_seed(seed)
    Z = torch.as_tensor(d["Z"], device=dev)
    K, dim = len(nets), Z.shape[1]
    spec = {}
    for s in ([t] if solo else TASKS):
        r, y = d["rows"][s], d["y"][s]
        allow = np.stack([np.isin(r, own) if s == t else ok[r] for own, ok, _ in nets])
        if s in BINARY:
            yt, cls, cw = torch.as_tensor(y, dtype=torch.float32, device=dev), None, None
            w = torch.as_tensor(weights(d, r) if s == "reject" else np.ones(len(r)),
                                dtype=torch.float32, device=dev)
        else:
            cls = np.array(sorted(set(y)))
            yt = torch.as_tensor(np.searchsorted(cls, y), device=dev)
            cnt = np.bincount(np.searchsorted(cls, y), minlength=len(cls))
            cw = torch.as_tensor(len(y) / (len(cls) * cnt), dtype=torch.float32, device=dev)
            w = None
        spec[s] = (torch.as_tensor(r, device=dev), torch.as_tensor(allow, dtype=torch.float32, device=dev),
                   yt, w, cls, cw)

    def param(*shape, scale):
        return (torch.randn(*shape, device=dev) * scale).requires_grad_()

    W1, b1 = param(K, dim, hidden, scale=dim ** -0.5), param(K, 1, hidden, scale=0.0)
    head = {s: (param(K, hidden, 1 if sp[4] is None else len(sp[4]), scale=hidden ** -0.5),
                param(K, 1, 1 if sp[4] is None else len(sp[4]), scale=0.0)) for s, sp in spec.items()}
    opt = torch.optim.AdamW([W1, b1] + [p for h in head.values() for p in h], 1e-3, weight_decay=0.05)
    for _ in range(steps):
        loss = 0.0
        for s, (r, allow, yt, w, cls, cw) in spec.items():
            pick = torch.multinomial(allow, batch, replacement=True)            # K x batch
            h = F.gelu(torch.baddbmm(b1, F.dropout(Z[r[pick]], 0.2), W1))
            o = torch.baddbmm(head[s][1], F.dropout(h, 0.5), head[s][0])
            if cls is None:
                loss = loss + F.binary_cross_entropy_with_logits(o[..., 0], yt[pick], weight=w[pick])
            else:
                loss = loss + F.cross_entropy(o.reshape(-1, len(cls)), yt[pick].reshape(-1), weight=cw)
        opt.zero_grad()
        loss.backward()
        opt.step()
    res = []
    cls = spec[t][4]
    with torch.no_grad():
        for k, (_, _, te) in enumerate(nets):
            h = F.gelu(Z[torch.as_tensor(te, device=dev)] @ W1[k] + b1[k])
            o = (h @ head[t][0][k] + head[t][1][k]).cpu().numpy()
            res.append(1 / (1 + np.exp(-o[:, 0])) if cls is None else cls[o.argmax(1)])
    return res


def metric(t, y, p, lenient=False):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    if t in BINARY:
        hard = (y == 0) | (y == 1)
        return roc_auc_score(y[hard], p[hard])
    if t == "kind":
        return balanced_accuracy_score(y, p)
    return float(np.mean([facets.agree(a, b) for a, b in zip(y, p)])) if lenient else float(np.mean(y == p))


def second(t, y, p):
    """The protocol's other number: log loss for the binary tasks, lenient for SEEN."""
    from sklearn.metrics import log_loss
    if t in BINARY:
        return log_loss((y >= 0.5).astype(int), np.clip(p, 1e-4, 1 - 1e-4))
    return metric(t, y, p, lenient=True) if t in SEEN else None


def paired(t, y, p, q, boots=1000):
    rng, d = np.random.default_rng(0), []
    for _ in range(boots):
        k = rng.integers(0, len(y), len(y))
        try:
            d.append(metric(t, y[k], p[k]) - metric(t, y[k], q[k]))
        except ValueError:          # a resample with one class
            pass
    return np.percentile(d, [2.5, 97.5])


def rate(d, n=100_000):
    """Head-only scoring rate: the vector read and prompt matvec are shared by
    every arm, and a stack is eight boosters where lgbm is one."""
    import torch
    reps = -(-n // len(d["ids"]))
    F = np.tile(d["F"], (reps, 1))[:n]
    got = {}
    t0 = time.time()
    m = gbm("pixel", d["F"][d["rows"]["pixel"]], d["y"]["pixel"])
    t0 = time.time()
    m.predict_proba(F)
    got["lgbm (one booster)"] = n / (time.time() - t0)
    dev = device()
    Z = torch.as_tensor(np.tile(d["Z"], (reps, 1))[:n], device=dev)
    W = torch.randn(Z.shape[1], 512, device=dev)
    H = torch.randn(512, 40, device=dev)
    torch.cuda.synchronize() if dev == "cuda" else None
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, n, 8192):
            (torch.nn.functional.gelu(Z[k:k + 8192] @ W) @ H).cpu()
    got[f"mlp (all heads, {dev})"] = n / (time.time() - t0)
    got["stack (8 boosters)"] = got["lgbm (one booster)"] / 8
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--extra")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--rows", help="an (ids, ...) npz to restrict the rows to; --extra implies its own")
    args = ap.parse_args()
    db = dbmod.connect()
    t0 = time.time()
    only = args.rows or args.extra
    d = load(db, args.extra, args.replace, only)
    out_path = (OUT.with_name(f"multitask_{args.extra[:-4]}{'_replace' if args.replace else ''}.json")
                if args.extra else OUT.with_name(f"multitask_rows_{only[:-4]}.json") if only else OUT)
    for t in TASKS:
        y = d["y"][t]
        desc = f"{int((y >= 0.5).sum())} yes" if t in BINARY else ", ".join(
            f"{k} {v}" for k, v in Counter(y).most_common())
        print(f"  {t:<9} {len(y):>6,} labels ({desc})", flush=True)
    L1 = level1(d)
    result = {"rate": rate(d), "tasks": {}}
    print("  scoring rate, img/s: " + ", ".join(f"{k} {v:,.0f}" for k, v in result["rate"].items()), flush=True)

    for t in args.tasks:
        t1 = time.time()
        others = np.hstack([L1[s] for s in TASKS if s != t])
        F2 = np.hstack([d["F"], others])
        arms = ["base"] + (["rule"] if t in ("dither", "edges") else []) + ["lgbm", "stack", "solo", "mlp"]
        runs, nets = [], []
        for seed in SEEDS:
            for tr, te in folds(d, t, seed):
                ok = ~exclude(d, te)
                y = dict(zip(d["rows"][t], d["y"][t]))
                ytr, w = np.array([y[r] for r in tr]), weights(d, tr) if t == "reject" else None
                runs.append({"seed": seed, "te": te, "y": np.array([y[r] for r in te]),
                             "base": base(d, t, tr, te),
                             "lgbm": out(t, gbm(t, d["F"][tr], ytr, w), d["F"][te]),
                             "stack": out(t, gbm(t, F2[tr], ytr, w), F2[te])})
                if t in ("dither", "edges"):
                    runs[-1]["rule"] = rule(d, t, tr, te)
                nets.append((tr, ok, te))
            print(f"  {t} seed {seed}: boosted arms done ({time.time() - t1:.0f}s)", flush=True)
        for arm, solo in (("solo", True), ("mlp", False)):
            t2 = time.time()
            for run, p in zip(runs, mlp(d, t, nets, solo=solo, steps=args.steps)):
                run[arm] = p
            print(f"  {t} {arm}: {len(nets)} nets in {time.time() - t2:.0f}s", flush=True)

        rep = {"n": len(d["y"][t]), "arms": {}}
        for arm in arms:
            per, lo, hi, sec = [], [], [], []
            for seed in SEEDS:
                rs = [r for r in runs if r["seed"] == seed]
                y = np.concatenate([r["y"] for r in rs])
                p = np.concatenate([r[arm] for r in rs])
                q = np.concatenate([r["base"] for r in rs])
                per.append(metric(t, y, p))
                sec.append(second(t, y, p))
                if arm != "base":
                    a, b = paired(t, y, p, q)
                    lo.append(a)
                    hi.append(b)
            rep["arms"][arm] = {"score": float(np.mean(per)), "seeds": list(map(float, per)),
                                "second": None if sec[0] is None else float(np.mean(sec)),
                                "vs_base": None if arm == "base" else
                                [float(np.mean(per) - rep["arms"]["base"]["score"]),
                                 float(np.mean(lo)), float(np.mean(hi))]}
            a = rep["arms"][arm]
            line = f"    {t:<9} {arm:<6} {a['score']:.4f}"
            line += "" if a["second"] is None else f"  ({'log loss' if t in BINARY else 'lenient'} {a['second']:.4f})"
            if a["vs_base"]:
                line += "  vs base {:+.4f} [{:+.4f}, {:+.4f}]".format(*a["vs_base"])
            print(line, flush=True)
        rep["test"] = [[int(d["ids"][r]) for r in run["te"]] for run in runs]
        rep["pred"] = {arm: [np.asarray(run[arm]).tolist() for run in runs] for arm in arms}
        result["tasks"][t] = rep
        out_path.write_text(json.dumps(result))     # a task at a time: an interrupt keeps the rest
    print(f"done in {time.time() - t0:.0f}s; predictions in {out_path}")


if __name__ == "__main__":
    main()

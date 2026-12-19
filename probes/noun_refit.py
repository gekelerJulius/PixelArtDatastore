"""Entry 140 (c): is the noun head under-fit? § 14ib and § 14ic closed every
decoder on top of the head and left "a better fit of the head itself". The
head as stored (`content_heads.fit`) is 300 full-batch Adam steps from zero:
its biases never arrived (§ 14ib) and nothing says its weights did. So refit
the same linear layer on the same rows to the end - minibatches, the bias
started at the noun's rate, stopped on the held-out tail's loss - and read it
where the stored one is read.

Arms, all one 1152 x 2,000 layer on the stored vector, no file opened:

* **stored** - `content_heads`' plain arm, the head entry 140's cut uses.
* **weight**, **cap 50k**, **vlm 50k** - the other stored fits: agreement as a
  sample weight, and `content_distill`'s two on its 50k asked rows (caption
  label, qwen3-vl's P(yes)). **stored + vlm** is their mean logit.
* **long**, **long vlm** - the refits: 200k caption rows, 50k P(yes) rows.
* **long, rate out** - `long` less each noun's training log-odds: a converged
  bias is the caption rate, which § 14ib measured as a loss within an image.
* **long + long vlm** - mean logit, both with the rate out.

Rulers: `noun_chain.within` and `content_chips.pairs` on the owner's chips
(`probe:content`), paired against stored; then entry 140's own deck
(`probe:caption`, nouns the captions wrote): pooled AUC present over absent,
alone and as `head + 4 x judge`, the score its cut is placed on.

A training row whose vector is a deck image's is dropped from the refits -
`content_heads.rows` excluded the cards dealt by 2026-09-30 and both decks have
grown since. The stored arms were fit before that and keep whatever they saw;
the count is printed.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/noun_refit.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from pad import db as dbmod
from pad import suspects

sys.path.insert(0, str(Path(__file__).parent))
import caption_invented as ci  # noqa: E402
import content_chips as cc  # noqa: E402
import content_distill as cd  # noqa: E402
import content_heads as ch  # noqa: E402
import noun_chain as nc  # noqa: E402

OUT = ch.HEADS.with_name("noun_refit.npz")
EPOCHS, BATCH, LR, PATIENCE = 200, 4096, 3e-3, 3
SAME = 0.99999          # cosine at which a training row is a deck image


def fit(X, T, name):
    """(W, b, log-odds of each noun's training rate) in X's own units. Adam on
    minibatches over standardised X, the bias started at the rate so no step is
    spent travelling there, stopped when the last `content_heads.HELD` of the
    rows (the tail the stored head held out too) stops improving. No penalty:
    `content_heads`' is 1.4e-9 a weight at C = 1, and the stop does that job."""
    import torch
    torch.manual_seed(0)
    cut = int(len(X) * (1 - ch.HELD))
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-6
    Xt, Tt = torch.from_numpy((X - mu) / sd), torch.from_numpy(T)
    rate = np.clip(T[:cut].mean(0), 1e-5, 1 - 1e-5)
    prior = np.log(rate / (1 - rate)).astype(np.float32)
    lin = torch.nn.Linear(X.shape[1], T.shape[1])
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.copy_(torch.from_numpy(prior))
    opt = torch.optim.Adam(lin.parameters(), lr=LR)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, state, stale, t0 = 1e9, None, 0, time.time()
    for ep in range(EPOCHS):
        for b in torch.randperm(cut).split(BATCH):
            opt.zero_grad()
            bce(lin(Xt[b]), Tt[b]).backward()
            opt.step()
        with torch.no_grad():
            v = sum(bce(lin(Xt[s:s + BATCH]), Tt[s:s + BATCH], reduction="sum").item()
                    for s in range(cut, len(X), BATCH)) / (len(X) - cut)
        print(f"    {name} epoch {ep:3d}: held-out loss a row {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v < best - 1e-4:
            best, stale = v, 0
            state = [lin.weight.detach().clone(), lin.bias.detach().clone()]
        elif (stale := stale + 1) >= PATIENCE:
            break
    W = state[0].numpy().T / sd[:, None]
    return W, state[1].numpy() - mu @ W, prior


def unseen(X, D):
    """Rows of X that are no deck image, by the vector: the 200k cache kept no ids."""
    Dn = (D / np.linalg.norm(D, axis=1, keepdims=True)).T
    return np.concatenate([(x / np.linalg.norm(x, axis=1, keepdims=True) @ Dn).max(1) < SAME
                           for x in np.array_split(X, 20)])


def refits(db, V, D):
    if OUT.exists():
        return dict(np.load(OUT))
    out = {}
    for name, (X, T) in (("long vlm", cd.labels(db)[1::2]), ("long", ch.data(db, V, ch.N)[:2])):
        keep = unseen(X, D)
        print(f"  {name}: {len(X):,} rows, {int((~keep).sum())} are deck images and dropped", flush=True)
        out[f"{name}_W"], out[f"{name}_b"], out[f"{name}_prior"] = fit(X[keep], T[keep], name)
        del X, T
    np.savez(OUT, **out)
    return out


def paired(name, v, d):
    return f"{name:22s} {v:.4f}" + ("" if d is None else
                                    "   {:+.4f} [{:+.4f}, {:+.4f}]".format(np.nanmean(d), *np.nanpercentile(d, [2.5, 97.5])))


def main():
    from sklearn.metrics import roc_auc_score
    db = dbmod.connect()
    h, hd = np.load(ch.HEADS), np.load(cd.OUT)
    V = list(h["vocab"])
    col = {w: j for j, w in enumerate(V)}
    rows = [r for r in cc.judged(db) if r[1] in col]
    cap, ok = ci.chips(db)
    vec = suspects.vectors(db, sorted({r[0] for r in rows} | set(cap)))
    db.rollback()
    ids = sorted(vec)
    at = {i: k for k, i in enumerate(ids)}
    D = np.stack([vec[i] for i in ids]).astype(np.float32)
    r = refits(db, V, D)
    db.rollback()
    lin = lambda W, b: D @ W + b  # noqa: E731
    Z = {"stored": lin(h["plain_W"], h["plain_b"]), "weight": lin(h["weight_W"], h["weight_b"]),
         "cap 50k": lin(hd["cap_W"], hd["cap_b"]), "vlm 50k": lin(hd["vlm_W"], hd["vlm_b"]),
         "long": lin(r["long_W"], r["long_b"]), "long vlm": lin(r["long vlm_W"], r["long vlm_b"])}
    Z["stored + vlm"] = (Z["stored"] + Z["vlm 50k"]) / 2
    Z["long, rate out"] = Z["long"] - r["long_prior"]
    Z["long vlm, rate out"] = Z["long vlm"] - r["long vlm_prior"]
    Z["long + long vlm"] = (Z["long, rate out"] + Z["long vlm, rate out"]) / 2

    rows = [x for x in rows if x[0] in at]
    asked = {}
    for i, n, o, _ in rows:
        asked.setdefault(i, {})[n] = o
    cards = {i: c for i, _, _, c in rows}
    for i, c in cards.items():
        c["chain"] = {a: {n: float(z[at[i], col[n]]) for n in asked[i]} for a, z in Z.items()}
    print(f"\n{len(rows):,} chips on {len(cards):,} images, {sum(x[2] for x in rows):,} present")
    wb, sb = {}, {}
    print(f"{'arm':22s} within one image, against stored [95%, paired over images]")
    for a in Z:
        v, wb[a] = nc.within(asked, cards, a)
        print(paired(a, v, None if a == "stored" else wb[a] - wb["stored"]), flush=True)
    # the refit against its own stored twin: same rows, same label, only the fit
    print("long vlm - vlm 50k    " + paired("", 0, wb["long vlm"] - wb["vlm 50k"])[29:])
    print(f"{'arm':22s} same noun across images, against stored")
    for a in Z:
        v, _, _, _, sb[a] = cc.pairs(rows, lambda n, c, a=a: c["chain"][a][n])
        print(paired(a, v, None if a == "stored" else sb[a] - sb["stored"]), flush=True)
    print("long vlm - vlm 50k    " + paired("", 0, sb["long vlm"] - sb["vlm 50k"])[29:])

    # entry 140's deck: the captions' own nouns, pooled (no noun has enough
    # chips for a per-noun reading there), the 2,000-noun vocabulary only
    yes = json.load(open(ci.CACHE))
    R = [(i, o, col[w], yes.get(str(i), {}).get(w)) for (i, w), o in ok.items() if w in col and i in at]
    R = [x for x in R if x[3] is not None]
    imgs = sorted({x[0] for x in R})
    y = np.array([x[1] for x in R])
    J = np.array([x[3] for x in R])
    where = {i: [k for k, x in enumerate(R) if x[0] == i] for i in imgs}
    rng = np.random.default_rng(140)
    boots = [np.concatenate([where[i] for i in rng.choice(imgs, len(imgs))]) for _ in range(1000)]
    print(f"\nentry 140's deck: {len(R)} in-vocabulary chips on {len(imgs)} images, {int((~y).sum())} absent")
    print(f"{'arm':22s} AUC alone, against stored            AUC of arm + 4 judge, against stored"
          "      absent among kept at 0.80 of present")
    base = {}
    for a, z in Z.items():
        s = np.array([z[at[x[0]], x[2]] for x in R])
        out = f"{a:22s}"
        for k, sc in enumerate((s, s + 4 * J)):
            b = np.array([roc_auc_score(y[ix], sc[ix]) for ix in boots])
            base.setdefault(k, b)
            out += paired("", roc_auc_score(y, sc), None if a == "stored" else b - base[k])[22:] + "   "
        keep = (s + 4 * J) >= np.quantile((s + 4 * J)[y], 0.2)
        print(out + f"{(~y[keep]).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()

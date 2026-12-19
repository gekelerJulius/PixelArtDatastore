"""Entry 101 part 2: one linear head per vocabulary noun over `emb_image`.

The label is "the `merged` caption names the noun" (spaCy lemmas, the same
`content_chips.nouns` the deck was dealt with), over `N` md5-ordered live
images with none of the chip deck's cards among them - the deck is the only
ruler, so it cannot also be training data. Each (image, noun) carries its
**agreement**: the share of the other witnesses present (florence2,
qwen3-vl, the author's title) that named it too. The image-text cosine is not
a term, for content_ridge's reason: it upweights what the vector already
explains, and the vector shares the captioners' errors (§ 14gq, OR 4.5).

Three arms, one head each per noun of the wide (2k) vocabulary, all fit
jointly as one multi-label logistic layer (a per-noun sklearn fit is ~100x the wall for the same model):

* **plain** - every row counts once.
* **weight** - agreement as a sample weight: how far the witnesses back the
  row's label (a for a positive, 1-a for a negative; 0.5 with no witness).
  Not a filter - that keeps only what every teacher finds easy.
* **feature** - agreement (and whether any witness exists) as two inputs
  beside the vector. At scoring time it reads the card's own captions, so this
  arm is a caption+image model and is scored as one.

Plus **zeroshot**: cosine to SigLIP2's text vector of "pixel art of a <noun>",
the no-training baseline the heads have to beat.

Everything is CPU, in parallel with a running pipeline:

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/content_heads.py [N]

writes `HEADS`, which `content_chips.py --tally` scores beside wd and the
captioners. Scoring the corpus afterwards is one 1152x2000 matmul per chunk of
stored vectors - no file is read. 2k nouns cost no more to score than the
deck's 100: what is closed is the ruler, not the heads.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
from content_chips import CARD, _nlp, load_vocab, nouns  # noqa: E402
from content_ridge import load_vectors  # noqa: E402

N = 200_000
WITNESS = ("florence2", "qwen3-vl", "dataset")
ARMS = ("plain", "weight", "feature")
HELD = 0.1              # md5 tail, for the fit's own convergence line only
HEADS = Path(os.environ.get("PAD_SCRATCH", "scratchpad")) / "content_heads.npz"
TEMPLATE = "pixel art of a {}"


def rows(db, n):
    """(ids, {source: [text or None]}), md5 order, chip-deck images excluded."""
    joins = "".join(f" LEFT JOIN captions o{k} ON o{k}.image_id = m.image_id AND o{k}.model = '{m}'"
                    for k, m in enumerate(WITNESS))
    q = ("SELECT m.image_id, m.text" + "".join(f", o{k}.text" for k in range(len(WITNESS)))
         + " FROM captions m JOIN images i ON i.id = m.image_id" + joins
         + " WHERE m.model = 'merged' AND i.state = 'live' AND i.clean_path IS NOT NULL"
         "   AND NOT EXISTS (SELECT 1 FROM image_facts f WHERE f.image_id = m.image_id"
         "                   AND f.attr = ?)"
         " ORDER BY md5(m.image_id::text) LIMIT ?")
    ids, txt = [], {m: [] for m in ("merged", *WITNESS)}
    for r in db.execute(q, (CARD, n)):
        ids.append(r[0])
        for k, m in enumerate(("merged", *WITNESS)):
            txt[m].append(r[1 + k])
    return ids, txt


def agreement(named, V):
    """[n, |V|] share of witnesses present that named each noun; nan with none.
    `named` {source: [set or None]}."""
    n = len(named["merged"])
    num, cnt = np.zeros((n, len(V)), np.float32), np.zeros(n, np.float32)
    col = {w: j for j, w in enumerate(V)}
    for m in WITNESS:
        for i, s in enumerate(named[m]):
            if s is None:
                continue
            cnt[i] += 1
            for w in s:
                if w in col:
                    num[i, col[w]] += 1
    with np.errstate(invalid="ignore"):
        return num / cnt[:, None]


def weights(Y, A):
    return np.where(np.isnan(A), 0.5, np.where(Y > 0, A, 1 - A)).astype(np.float32)


def features(A):
    """The feature arm's input: the vector, agreement (0 with no witness) and a
    has-witness flag, per noun - so [n, |V|, 1152 + 2] is never built, the
    two extra columns get their own per-noun weights instead."""
    return np.nan_to_num(A), (~np.isnan(A)).astype(np.float32)


def fit(X, Y, W=None, A=None, epochs=300, C=1.0):
    """Full-batch Adam on a 1152 x |V| logistic layer over standardised X;
    (coef, bias, extra) in X's own units. The penalty is sklearn's C, per noun:
    unstandardised (sd 0.017) at a flat 1e-4 the heads sat at 0.70 held-out
    macro, where sklearn's per-noun fits of the same rows reach 0.77-0.97 -
    Adam cannot grow weights that large in 300 steps."""
    import torch
    torch.manual_seed(0)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt, Yt = torch.from_numpy((X - mu) / sd), torch.from_numpy(Y)
    wd = 1 / (2 * C * len(X) * Y.shape[1])
    Wt = None if W is None else torch.from_numpy(W)
    lin = torch.nn.Linear(X.shape[1], Y.shape[1])
    ex = torch.zeros(2, Y.shape[1], requires_grad=True)
    if A is not None:
        a, h = (torch.from_numpy(z) for z in features(A))
    opt = torch.optim.Adam([*lin.parameters(), ex], lr=1e-2, weight_decay=0)
    t0 = time.time()
    for e in range(epochs):
        opt.zero_grad()
        z = lin(Xt)
        if A is not None:
            z = z + a * ex[0] + h * ex[1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Yt, weight=Wt)
        (loss + wd * lin.weight.pow(2).sum()).backward()
        opt.step()
        if e % 50 == 0 or e == epochs - 1:
            print(f"    epoch {e}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    Wn = lin.weight.detach().numpy().T / sd[:, None]
    return Wn, lin.bias.detach().numpy() - mu @ Wn, ex.detach().numpy().copy()


def score(arm, X, A, h):
    """[n, |V|] logits; `A` is the agreement (nan with no witness)."""
    z = X @ h[f"{arm}_W"] + h[f"{arm}_b"]
    if arm == "feature":
        a, w = features(A)
        z = z + a * h["feature_ex"][0] + w * h["feature_ex"][1]
    return z


def data(db, V, n):
    """X, Y, A for `n` rows, cached beside HEADS: spaCy over four captioners is
    the expensive half (278s of 200k rows), the fit a couple of minutes."""
    key = HEADS.with_name(f"content_heads-data-{n}-{len(V)}.npz")
    if key.exists():
        z = np.load(key)
        return z["X"], z["Y"], z["A"]
    t0 = time.time()
    ids, txt = rows(db, n)
    print(f"{len(ids):,} rows ({time.time() - t0:.0f}s)", flush=True)
    nlp, named = _nlp(), {}
    for m, col in txt.items():
        have = [k for k, t in enumerate(col) if t]
        got = nouns([col[k] for k in have], nlp, n_process=6)
        named[m] = [None] * len(col)
        for k, s in zip(have, got):
            named[m][k] = s
        print(f"  nouns {m}: {len(have):,} captions ({time.time() - t0:.0f}s)", flush=True)
    col = {w: j for j, w in enumerate(V)}
    Y = np.zeros((len(ids), len(V)), np.float32)
    for i, s in enumerate(named["merged"]):
        for w in s or ():
            if w in col:
                Y[i, col[w]] = 1
    A = agreement(named, V)
    X, ok = load_vectors(db, ids)
    X, Y, A = X[ok], Y[ok], A[ok]
    np.savez(key, X=X, Y=Y, A=A)
    return X, Y, A


def main():
    from sklearn.metrics import roc_auc_score
    db = dbmod.connect()
    V = load_vocab(wide=True)
    t0 = time.time()
    X, Y, A = data(db, V, int(sys.argv[1]) if len(sys.argv) > 1 else N)
    cut = int(len(X) * (1 - HELD))
    print(f"{len(X):,} with vectors; positives per noun min {int(Y.sum(0).min())}"
          f" median {int(np.median(Y.sum(0)))}; witness on {(~np.isnan(A[:, 0])).mean():.3f}",
          flush=True)
    out = {"vocab": np.array(V)}
    for arm in ARMS:
        print(f"  arm {arm}", flush=True)
        W_, b, ex = fit(X[:cut], Y[:cut], W=weights(Y[:cut], A[:cut]) if arm == "weight" else None,
                        A=A[:cut] if arm == "feature" else None)
        out.update({f"{arm}_W": W_, f"{arm}_b": b, f"{arm}_ex": ex})
        z = score(arm, X[cut:], A[cut:], out)
        # the caption label on held-out rows: a convergence line, not a result -
        # it is the label the arm was fit to (§ 14u)
        a = [roc_auc_score(Y[cut:, j], z[:, j]) for j in range(len(V))
             if 0 < Y[cut:, j].sum() < len(Y) - cut]
        print(f"    held-out caption-label AUC, macro {np.mean(a):.3f} over {len(a)} nouns", flush=True)
    from pad import embed
    out["zeroshot_T"] = embed.query_text([TEMPLATE.format(w) for w in V]).T.astype(np.float32)
    HEADS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(HEADS, **out)
    print(f"-> {HEADS} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

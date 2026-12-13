"""Does the noun head rank better if its top noun is explained away before the
rest are read? (entry 140, after § 14ib: a re-read that comes from caption
co-occurrence loses to the head as stored, so these re-reads use the image,
the head's own geometry or a dictionary, and no caption statistic.)

Three ways to stop one thing in the image being counted under several nouns,
each taking the head's top `k` nouns in turn:

* **explain** - matching pursuit. Take the top noun's direction out of the
  (centred) image vector and score every noun again on what is left. The
  direction is the head's weight column (`W`), SigLIP's text embedding of
  "pixel art of a <noun>" (`text`), or the mean vector of the training images
  whose caption has the noun, less the mean of all (`proto`).
* **nms cos** - box NMS on nouns: subtract `lam * cos+(W_k, W_j) * z_k` from
  every other noun j. `explain W` is this with a signed cosine, a norm ratio
  and no knob; this one only ever pushes down.
* **nms syn / hyper / sib** - the same with WordNet's word for "the same
  thing" in place of the cosine: a shared synset (sword, blade), then also an
  ancestor (sword, weapon), then also a near sibling (sword, dagger).

All of them remove *redundancy*, and the owner's chips record *presence*: a
dagger beside a sword is present, and so is the weapon a sword is. So the
table opens with how often both nouns of a related pair were marked present
on one image, which is the ceiling on what suppressing that relation can do
to these rulers, and the arms are then scored like `noun_chain`'s: same-noun
pairs across images and `noun_chain.within`, paired against the head as
stored.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/noun_explain.py
"""
import sys
from pathlib import Path

import numpy as np

from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
import content_chips as cc  # noqa: E402
import content_heads as ch  # noqa: E402
import noun_chain as nc  # noqa: E402

KS = (1, 3, 12)
LAMS = (0.25, 1.0)
# ponytail: a word is its first two noun senses, with no disambiguation ("cat"
# is also "guy"); a sense tagger over the caption if a lexical arm ever wins
SENSES, UP = 2, 3


def lexical(V):
    """{relation: bool [|V|, |V|]}, nested: syn in hyper in sib. An ancestor
    is at most UP hypernym steps away, or "object" would be everyone's; a
    sibling shares one within two steps of both (sword and dagger meet at
    weapon, one step and two)."""
    from nltk.corpus import wordnet as wn
    own, every, near, far = [], [], [], []
    for w in V:
        s = set(wn.synsets(str(w), "n")[:SENSES])
        every.append(set(wn.synsets(str(w), "n")))
        lv = [s]
        for _ in range(UP):
            lv.append({h for x in lv[-1] for h in x.hypernyms()})
        own.append(s)
        near.append(set().union(*lv[1:3]))
        far.append(set().union(*lv[1:]))
    v = len(V)
    syn, hyp, sib = (np.zeros((v, v), bool) for _ in range(3))
    for a in range(v):
        for b in range(a + 1, v):
            # a main sense of one among any sense of the other: "sword" is blade's fourth
            syn[a, b] = bool(own[a] & every[b]) or bool(own[b] & every[a])
            hyp[a, b] = syn[a, b] or bool(own[a] & far[b]) or bool(own[b] & far[a])
            sib[a, b] = hyp[a, b] or bool(near[a] & near[b])
    return {"syn": syn | syn.T, "hyper": hyp | hyp.T, "sib": sib | sib.T}


def related(W, V):
    """{relation: [|V|, |V|]}: the head's weight cosines, clipped at 0 with a
    zero diagonal, and `lexical`'s three."""
    U = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    cos = np.clip(U.T @ U, 0, None)
    np.fill_diagonal(cos, 0)
    return {"cos": cos, **lexical(V)}


def reask(db):
    """Deal every related pair the owner answered on one image, with either
    noun present, to /label?q=again - the two chips side by side, so "dagger"
    is answered beside "sword" and not before it (owner, 2026-10-11: a sword
    was marked dagger -> yes as close enough, then sword -> yes; § 14ic's rate
    table counts that as two things present). The one-present pairs go too, or
    every card would be known to be a double yes. `content_chips.reask`'s
    rows, so the newest answer is the one `judged` reads."""
    import random
    from pad import pg
    h = np.load(ch.HEADS)
    V = list(h["vocab"])
    col = {w: j for j, w in enumerate(V)}
    R = related(h["plain_W"].astype(np.float64), V)
    near = (R["cos"] > 0.3) | R["sib"]
    asked = {}
    for i, n, ok, _ in cc.judged(db):
        if n in col:
            asked.setdefault(i, {})[n] = ok
    deal = {}
    for i, a in asked.items():
        ns = list(a)
        for p in range(len(ns)):
            for q in range(p + 1, len(ns)):
                if near[col[ns[p]], col[ns[q]]] and (a[ns[p]] or a[ns[q]]):
                    deal.setdefault(i, set()).update((ns[p], ns[q]))
    ids = sorted(deal)
    random.Random(0).shuffle(ids)
    now = dbmod.utcnow()
    rows = [(i, f"reask:v:{cc.PREFIX}{w}", "deck", "content-card", float(k), now)
            for k, i in enumerate(ids) for w in sorted(deal[i])]
    db.executemany(pg.FACT, rows)
    db.commit()
    print(f"{len(ids)} cards, {len(rows)} chips dealt to /label?q=again")


def nms(z, R, k, lam):
    """Every noun's logit after the top `k` each took `lam * R[top] * its own
    logit` off the rest; a committed noun keeps the logit it was picked at."""
    adj, out, free = z.astype(np.float64).copy(), np.empty(len(z)), np.ones(len(z), bool)
    for _ in range(k):
        j = int(np.where(free, adj, -np.inf).argmax())
        out[j], free[j] = adj[j], False
        adj -= lam * R[j] * max(adj[j], 0.0)     # a top noun the head itself doubts suppresses nothing
    out[free] = adj[free]
    return out


def explain(x, W, b, D, k):
    """Every noun's logit after the top `k` nouns' unit directions `D[:, j]`
    were projected out of the centred vector `x` in turn."""
    x = x.astype(np.float64).copy()
    z = x @ W + b
    out, free = np.empty(len(z)), np.ones(len(z), bool)
    for _ in range(k):
        j = int(np.where(free, z, -np.inf).argmax())
        out[j], free[j] = z[j], False
        x -= max(x @ D[:, j], 0.0) * D[:, j]     # only what is there: a negative share is not evidence to remove
        z = x @ W + b
    out[free] = z[free]
    return out


def main():
    from pad import suspects, util
    db = dbmod.connect()
    h = np.load(ch.HEADS)
    V = list(h["vocab"])
    col = {w: j for j, w in enumerate(V)}
    W = h["plain_W"].astype(np.float64)
    d = np.load(ch.HEADS.with_name(f"content_heads-data-{ch.N}-{len(V)}.npz"))
    X, Y = d["X"], d["Y"]
    mu = X.mean(0, dtype=np.float64)
    b = h["plain_b"] + mu @ W                      # the head, read off a centred vector
    unit = lambda M: M / (np.linalg.norm(M, axis=0, keepdims=True) + 1e-12)
    D = {"W": unit(W), "text": unit(h["zeroshot_T"].astype(np.float64)),
         "proto": unit((X.T @ Y / np.maximum(Y.sum(0), 1)).astype(np.float64) - mu[:, None])}
    del X, Y
    R = related(W, V)
    for name, r in R.items():
        top = np.dstack(np.unravel_index(np.argsort(-np.triu(r, 1).astype(float), None)[:10], r.shape))[0]
        print(f"  {name}: {int((r > (0.3 if name == 'cos' else 0)).sum() // 2):,} pairs"
              f"{' over 0.3' if name == 'cos' else ''}; " + ", ".join(f"{V[a]}/{V[b]}" for a, b in top), flush=True)

    rows = [r for r in cc.judged(db) if r[1] in col]
    cards = {i: c for i, _, _, c in rows}
    vec = suspects.vectors(db, list(cards))
    db.rollback()
    rows = [r for r in rows if r[0] in vec]
    cards = {i: c for i, c in cards.items() if i in vec}
    asked = {}
    for i, n, ok, _ in rows:
        asked.setdefault(i, {})[n] = ok
    print(f"{len(rows):,} chips on {len(cards):,} images, {sum(r[2] for r in rows):,} present", flush=True)

    # the ceiling: a related pair asked on one image, and what the owner said of the two
    print(f"{'relation':8s} pairs asked together   both present, of those with either [95%]   neither")
    for name, r in {**R, "any": np.ones_like(R["syn"])}.items():
        both = one = none = 0
        for a in asked.values():
            ns = list(a)
            for p in range(len(ns)):
                for q in range(p + 1, len(ns)):
                    if r[col[ns[p]], col[ns[q]]] > (0.3 if name == "cos" else 0):
                        k = a[ns[p]] + a[ns[q]]
                        both, one, none = both + (k == 2), one + (k == 1), none + (k == 0)
        lo, hi = util.ci(both, both + one) if both + one else (np.nan, np.nan)
        print(f"{name:8s} {both + one + none:6d}                 {both:5d} / {both + one:5d} = "
              f"{both / max(both + one, 1):.3f} [{lo:.3f}, {hi:.3f}]             {none:5d}", flush=True)

    for i, c in cards.items():
        x = vec[i].astype(np.float64) - mu
        z = x @ W + b
        ns = list(asked[i])
        js = [col[n] for n in ns]
        s = c["chain"] = {"head": dict(zip(ns, z[js]))}       # `noun_chain.within` reads this key
        for k in KS:
            for name, dirs in D.items():
                s[f"explain {name} {k}"] = dict(zip(ns, explain(x, W, b, dirs, k)[js]))
            for name, r in R.items():
                for lam in LAMS:
                    s[f"nms {name} {lam:g} {k}"] = dict(zip(ns, nms(z, r, k, lam)[js]))
    arms = list(next(iter(cards.values()))["chain"])
    wb, boot, line = {}, {}, {}
    for arm in arms:
        v, wb[arm] = nc.within(asked, cards, arm)
        line[arm] = f"{arm:20s} {v:.4f}" + ("                           " if arm == "head" else
                    " {:+.4f} [{:+.4f}, {:+.4f}]".format(v - nc.within(asked, cards, "head")[0],
                                                          *np.percentile(wb[arm] - wb["head"], [2.5, 97.5])))
    print(f"{'arm':20s} within-image, against the head      same-noun pairs, against the head")
    for arm in arms:
        v, _, lo, hi, boot[arm] = cc.pairs(rows, lambda n, c, a=arm: float(c["chain"][a][n]))
        dd = boot[arm] - boot["head"]
        print(line[arm] + f"   {v:.4f} " + (f"[{lo:.4f}, {hi:.4f}]" if arm == "head" else
              "{:+.4f} [{:+.4f}, {:+.4f}]".format(np.nanmean(dd), *np.nanpercentile(dd, [2.5, 97.5]))), flush=True)
    lo, hi = np.percentile(wb["head"], [2.5, 97.5])
    print(f"  head within-image [95%]: [{lo:.4f}, {hi:.4f}]")
    return asked, cards


if __name__ == "__main__":
    reask(dbmod.connect()) if "--reask" in sys.argv else main()

"""todo/139 step 3: what does the stored vector hold beyond nouns? A prefix
captioner on `emb_image` (option 2) can only write what the vector holds, so
before its card hour: is "holding", "on top of", "two" readable from it?

The label is "the captioner wrote this lemma" - no person has graded a
relation (that ruler is step 4), so an AUC here says what a student of these
captions could learn, not that the relation is true. And a verb rides on its
nouns ("riding" on "horse"), so the vector's raw AUC on it is mostly a noun
AUC. The number that answers the entry is therefore the *increment*: one
logistic per word on the caption's own vocabulary nouns, and one on those
nouns plus the vector, scored on held-out families. If the vector adds
nothing to the nouns the caption already names, a prefix captioner adds
prose and no relations. Nouns get the same treatment (each predicted from the
*other* nouns, with and without the vector) as the scale to read it on.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python probes/relation_words.py merged
    ... relation_words.py qwen3-vl
    ... relation_words.py qwen3-vl facing
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pad import db as dbmod
from pad import nouns, pg

sys.path.insert(0, str(Path(__file__).parent))
from content_ridge import load_vectors  # noqa: E402

N = 200_000
PER = 40          # words a class
FLOOR = 0.005     # of captions: under it a held-out fifth has < 200 positives
CLASSES = {"VERB": "verb", "ADP": "preposition", "NUM": "count", "NOUN": "noun"}
# the captioners' openers and the medium, which every caption carries
STOP = set("be have depict show feature include appear use create make set give display contain"
           " represent suggest resemble consist of in with a an the art pixel image style".split())
COUNT = set("one two three four five six seven eight nine ten several multiple many pair single"
            " row group both each".split())


def parse(texts):
    """Per caption, the set of (class, lemma) it uses. No parser: POS and lemma
    are the tagger's, and the dependency parse is 3x the cost."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    out = []
    for k, d in enumerate(nlp.pipe(texts, n_process=10, batch_size=1000)):
        s = set()
        for t in d:
            w = t.lemma_.lower()
            if w in COUNT:
                s.add(("NUM", w))
            elif t.pos_ in CLASSES and t.pos_ != "NUM" and w.isalpha() and w not in STOP:
                s.add((t.pos_, w))
        out.append(s)
        if k % 50_000 == 0:
            print(f"    parsed {k:,}/{len(texts):,}", flush=True)
    return out


def fit(Xa, Y, Xb, iters=300):
    """Held-out logits of one multi-label logistic, every word at once.

    Full-batch L-BFGS, because the problem is convex and minibatch AdamW did
    not get there: at 10 epochs the noun arm's median AUC was 0.674 and at 20
    it was 0.743, and nouns + vector scored *under* the vector alone - so the
    shortfall of an unfinished fit was being read as what the vector adds."""
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(12)
    Xa, Xb, Yt = torch.from_numpy(Xa), torch.from_numpy(Xb), torch.from_numpy(Y)
    net = torch.nn.Linear(Xa.shape[1], Y.shape[1])
    torch.nn.init.zeros_(net.weight)
    opt = torch.optim.LBFGS(net.parameters(), max_iter=iters, history_size=20,
                            line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        out = (torch.nn.functional.binary_cross_entropy_with_logits(net(Xa), Yt)
               + 1e-4 * net.weight.pow(2).sum() / Y.shape[1])
        out.backward()
        return out
    opt.step(loss)
    with torch.no_grad():
        return net(Xb).numpy()


def auc(S, Y):
    """Per column, by ranks (Mann-Whitney)."""
    from scipy.stats import rankdata
    pos = Y.sum(0)
    return ((rankdata(S, axis=0) * Y).sum(0) - pos * (pos + 1) / 2) / (pos * (len(Y) - pos))


def load(model, N):
    db = dbmod.connect()
    t0 = time.time()
    rows = db.execute(
        "SELECT c.image_id, c.text, f.id FROM captions c JOIN images i ON i.id = c.image_id"
        f" LEFT JOIN ({pg._FAMILY}) f ON f.image_id = c.image_id"
        f" WHERE c.model = ? AND c.text <> '' AND i.state = 'live' AND {pg.gate_sql()}"
        " ORDER BY md5(c.image_id::text) LIMIT ?", (model, N)).fetchall()
    X, ok = load_vectors(db, [r[0] for r in rows])
    rows = [r for r, k in zip(rows, ok) if k]
    X = X[ok]
    print(f"{len(rows):,} gated live {model} captions with a vector, {time.time() - t0:.0f}s", flush=True)
    # a recolour shares its family's caption, so a family is on one side
    fam = np.array([r[2] if r[2] is not None else -r[0] for r in rows])
    return rows, X, (fam * 2654435761 % 5) == 0


def facing(model, N=N):
    """The control with a known answer in doubt: the flip is not an axis of the
    pooled vector (§ 14ff), so which way a figure faces should be the word the
    vector cannot give. Only captions that name exactly one side."""
    import re
    rows, X, held = load(model, N)
    side = [set(re.findall(r"\b(?:fac\w+|look\w+|point\w+)(?: to(?:ward)?s?)?(?: the)? (left|right)\b",
                           r[1].lower())) for r in rows]
    use = np.array([len(s) == 1 for s in side])
    y = np.array([s == {"left"} for s in side], np.float32)[:, None]
    a, b = use & ~held, use & held
    Xs = (X - X[a].mean(0)) / (X[a].std(0) + 1e-6)
    S, Yh = fit(Xs[a], y[a], Xs[b]), y[b]
    rng = np.random.default_rng(139)
    boot = [auc(S[j], Yh[j])[0] for j in (rng.integers(0, len(Yh), len(Yh)) for _ in range(1000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{model}: {use.sum():,} of {len(rows):,} captions name one side ({y[use].mean():.3f} left),"
          f" {b.sum():,} held out; left against right from the vector: AUC {auc(S, Yh)[0]:.3f}"
          f" [{lo:.3f}, {hi:.3f}]")


def main(model, N=N):
    t0 = time.time()
    rows, X, held = load(model, N)
    sets = parse([r[1] for r in rows])
    n = Counter(w for s in sets for w in s)
    V = [str(v) for v in nouns.head()["vocab"]]
    targets, bag = [], set(V)
    for c in CLASSES:
        top = [w for w, k in n.most_common() if w[0] == c and k >= FLOOR * len(rows)
               and (c != "NOUN" or w[1] in bag)]
        # nouns: PER spread over the same frequency range, not the 40 commonest
        targets += top[:PER] if c != "NOUN" else top[::max(1, len(top) // PER)][:PER]
    # a target noun leaves the bag, or it would predict itself
    feats = [v for v in V if ("NOUN", v) not in targets]
    fat, tat = {v: k for k, v in enumerate(feats)}, {w: k for k, w in enumerate(targets)}
    B = np.zeros((len(rows), len(feats)), np.float32)
    Y = np.zeros((len(rows), len(targets)), np.float32)
    for r, s in enumerate(sets):
        for w in s:
            if w in tat:
                Y[r, tat[w]] = 1
            elif w[0] == "NOUN" and w[1] in fat:
                B[r, fat[w[1]]] = 1
    Xs = (X - X[~held].mean(0)) / (X[~held].std(0) + 1e-6)
    print(f"{len(targets)} target words, {len(feats)} noun features, {held.sum():,} held-out rows"
          f" of {len(rows):,}; a caption names {B.sum(1).mean():.1f} of them", flush=True)

    S = {}
    for name, F in (("vector", Xs), ("nouns", B), ("both", np.hstack([B, Xs]))):
        S[name] = fit(F[~held], Y[~held], F[held])
        print(f"    fitted {name}, {time.time() - t0:.0f}s", flush=True)
    Yh = Y[held]
    A = {k: auc(v, Yh) for k, v in S.items()}
    # an under-fitted noun arm would hand its shortfall to "beyond"
    twice = auc(fit(B[~held], Y[~held], B[held], iters=600), Yh)
    print(f"noun arm at twice the iterations: median AUC {np.median(twice):.4f} against"
          f" {np.median(A['nouns']):.4f}, largest move {np.abs(twice - A['nouns']).max():.4f};"
          f" words where nouns + vector is under the vector: {(A['both'] < A['vector'] - 0.005).sum()}",
          flush=True)
    cls = np.array([w[0] for w in targets])

    # the probe's own seed: these intervals are cited
    rng = np.random.default_rng(139)
    boot = {c: [] for c in CLASSES}
    for b in range(200):
        j = rng.integers(0, len(Yh), len(Yh))
        a = {k: auc(v[j], Yh[j]) for k, v in S.items()}
        for c in CLASSES:
            m = cls == c
            boot[c].append((np.median(a["vector"][m]), np.median(a["nouns"][m]),
                            np.median((a["both"] - a["nouns"])[m])))
        if b % 50 == 0:
            print(f"    bootstrap {b}/200", flush=True)

    print(f"\n{model}: held-out AUC, median over the class's words [95% over rows]")
    print("class        words  vector               its nouns            vector beyond its nouns")
    for c, label in CLASSES.items():
        m = cls == c
        if not m.any():
            continue
        lo, hi = np.percentile(np.array(boot[c]), [2.5, 97.5], axis=0)
        pt = (np.median(A["vector"][m]), np.median(A["nouns"][m]), np.median((A["both"] - A["nouns"])[m]))
        print(f"{label:12} {m.sum():5}  " + "  ".join(
            f"{p:+.3f} [{a:+.3f}, {b:+.3f}]" if k == 2 else f"{p:.3f} [{a:.3f}, {b:.3f}]"
            for k, (p, a, b) in enumerate(zip(pt, lo, hi))))
    print("\nword              share  vector  nouns   both  beyond")
    for k in np.lexsort((-(A["both"] - A["nouns"]), cls)):
        c, w = targets[k]
        print(f"{CLASSES[c][:4]} {w:12} {Y[:, k].mean():.3f}   {A['vector'][k]:.3f}  {A['nouns'][k]:.3f}"
              f"  {A['both'][k]:.3f}  {A['both'][k] - A['nouns'][k]:+.3f}")


if __name__ == "__main__":
    (facing if "facing" in sys.argv else main)(sys.argv[1], *(int(a) for a in sys.argv[2:] if a.isdigit()))

"""Entry 101: qwen3-vl's P(yes) as the heads' training label instead of the caption's.

The yes/no question scores 0.889-0.895 on the deck against the caption-fit
head's 0.834, but at 29-42 requests/s it can never score the corpus. It can
label a sample: if heads fit on P(yes) beat heads fit on caption nouns *over
the same rows*, the teacher is worth its hours and the next step is more
rows, not more prompts.

Over `N` md5-ordered images (content_heads.rows, so no deck card is among
them) each image is asked about its candidates - every noun merged, florence2,
qwen3-vl or the author named, plus the 2k plain head's top `TOPK` - with the
image-first prompt (content_vlm "yesno-img"). Every candidate merged did not
name is a negative the caption label simply asserts; the VLM is asked about
them instead. Two arms, same rows, same fit:

* **cap** - the merged caption's nouns, content_heads' plain label.
* **vlm** - the same matrix with every asked entry replaced by P(yes).

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh content-distill env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_distill.py ask
    ./run-all.sh
    taskset -c 0-7 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_distill.py fit
    ./gpu-job.sh content-mlp env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_distill.py mlp     # or: ablate [arm,arm]
    ./gpu-job.sh content-ft .venv/bin/python -m pad finetune --content scratchpad/content_distill-data.npz
    ./gpu-job.sh content-gate env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_distill.py tower pixel_content
    ./gpu-job.sh content-nouns env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/content_distill.py textnouns
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/content_distill.py gap      # or: combine, search

`ask` appends to `ASKED` per image, so an interrupted pass resumes.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from pad import attrs, util
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
import content_heads as ch  # noqa: E402
import content_vlm as cv  # noqa: E402
from content_chips import _nlp, judged, load_vocab, nouns, pairs  # noqa: E402
from content_ridge import load_vectors  # noqa: E402

N = 50_000            # the first read was 10_000; md5 order makes it a prefix of this
SCRATCH = Path(os.environ.get("PAD_SCRATCH", "scratchpad"))
ASKED = SCRATCH / "content_distill-asked.jsonl"
OUT = SCRATCH / "content_distill.npz"


def candidates(db, V):
    """ids, {source: [noun set or None]}, {id: candidate nouns in V}."""
    ids, txt = ch.rows(db, N)
    nlp, named = _nlp(), {}
    for m, col in txt.items():
        have = [k for k, t in enumerate(col) if t]
        named[m] = [None] * len(col)
        for k, s in zip(have, nouns([col[k] for k in have], nlp, n_process=6)):
            named[m][k] = s
    top = cv.topk(db, ids)
    inV = set(V)
    cand = {i: sorted(({w for m in named for w in (named[m][k] or ())} | set(top.get(i, ()))) & inV)
            for k, i in enumerate(ids)}
    return ids, named, cand


def ask(db):
    V = load_vocab(wide=True)
    ids, _, cand = candidates(db, V)
    done = {json.loads(line)["id"] for line in ASKED.open()} if ASKED.exists() else set()
    todo = [i for i in ids if i not in done]
    paths = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images WHERE id = ANY(?)",
                            (todo,)).fetchall())
    print(f"{len(todo):,} of {len(ids):,} to ask, {np.mean([len(cand[i]) for i in ids]):.1f}"
          " candidates per image", flush=True)
    t0, n = time.time(), 0
    with ASKED.open("a") as f:
        for i, r in util.tmap(lambda i: (i, cv.ask("yesno-img", paths[i], cand[i])), todo,
                              workers=attrs.PARALLEL):
            f.write(json.dumps({"id": i, "yes": (r or {}).get("yes", {})}) + "\n")
            n += 1
            if n % 200 == 0:
                f.flush()
                dt = time.time() - t0
                print(f"  {n:,}/{len(todo):,}  {n / dt * 60:.0f} img/min,"
                      f" {len(cv.PREFILL) / dt:.1f} req/s", flush=True)


def labels(db):
    """ids, X, caption labels Y, P(yes) labels S over the asked rows, cached:
    spaCy over four captioners is minutes and every arm reads the same matrix."""
    key = SCRATCH / "content_distill-data.npz"
    if key.exists():
        z = np.load(key)
        return list(z["ids"]), z["X"], z["Y"], z["S"]
    V = load_vocab(wide=True)
    col = {w: j for j, w in enumerate(V)}
    got = {}
    for line in ASKED.open():
        r = json.loads(line)
        got[r["id"]] = r["yes"]
    ids, named, _ = candidates(db, V)
    keep = [k for k, i in enumerate(ids) if got.get(i)]
    ids = [ids[k] for k in keep]
    Y = np.zeros((len(ids), len(V)), np.float32)
    for r, k in enumerate(keep):
        for w in named["merged"][k] or ():
            if w in col:
                Y[r, col[w]] = 1
    S = Y.copy()
    for r, i in enumerate(ids):
        for w, p in got[i].items():
            S[r, col[w]] = p
    X, ok = load_vectors(db, ids)
    ids, X, Y, S = [i for i, o in zip(ids, ok) if o], X[ok], Y[ok], S[ok]
    asked = sum(len(got[i]) for i in ids)
    flip = ((S > 0.5) != (Y > 0.5)).sum()
    print(f"{len(X):,} rows, {asked:,} asked; P(yes) disagrees with the caption on {flip:,}"
          f" ({(S[Y > 0] < 0.5).sum():,} caption nouns denied, {((S > 0.5) & (Y == 0)).sum():,} added)",
          flush=True)
    np.savez(key, ids=np.array(ids), X=X, Y=Y, S=S)
    return ids, X, Y, S


def fit(db):
    _, X, Y, S = labels(db)
    h0 = np.load(ch.HEADS)
    out = {"vocab": h0["vocab"], "zeroshot_T": h0["zeroshot_T"],
           "head_W": h0["plain_W"], "head_b": h0["plain_b"]}
    for arm, T in (("cap", Y), ("vlm", S)):
        print(f"  arm {arm}", flush=True)
        W, b, _ = ch.fit(X, T)
        out.update({f"{arm}_W": W, f"{arm}_b": b})
    np.savez(OUT, **out)
    deck(db)


def deck(db):
    """Both arms and the 200k caption head on the chip deck, paired."""
    import content_chips as cc
    ch.HEADS, ch.ARMS = OUT, ("cap", "vlm", "head")
    rows = judged(db)
    wide = set(load_vocab(wide=True))
    rows = [r for r in rows if r[1] in wide]
    S = cc.heads(db, rows)
    # equal-weight logits, so no weight is picked on the deck it is scored on
    S["head:ens"] = lambda n, c: (S["head:vlm"](n, c) + S["head:head"](n, c)) / 2
    res = {a: pairs(rows, S[f"head:{a}"]) for a in (*ch.ARMS, "ens")}
    for a, (v, k, lo, hi, _) in res.items():
        print(f"  {a:5s} same-noun pairs {v:.3f} [{lo:.3f}, {hi:.3f}] of {k}")
    for a, b, what in (("vlm", "cap", f"same {N:,} rows"), ("vlm", "head", "200k caption rows"),
                       ("ens", "vlm", "vlm + 200k head"), ("ens", "head", "vlm + 200k head")):
        d = res[a][4] - res[b][4]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        print(f"  {a} - {b} ({what}): {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")


MLP = SCRATCH / "content_distill-mlp.npz"


def net(depth, width, drop, dim=1152, out=2000):
    import torch

    class Head(torch.nn.Module):
        # the linear skip starts at the linear head's hypothesis class, so a
        # miss is not a head that could not even be linear (content_head.py)
        def __init__(s):
            super().__init__()
            s.lin = torch.nn.Linear(dim, out)
            layers, k = [], dim
            for _ in range(depth):
                layers += [torch.nn.Linear(k, width), torch.nn.GELU(), torch.nn.Dropout(drop)]
                k = width
            s.mlp = torch.nn.Sequential(*layers, torch.nn.Linear(k, out))

        def forward(s, x):
            return s.lin(x) + s.mlp(x)

    return Head()


def train(m, X, S, Xv, Sv, epochs=200, patience=6, bs=1024):
    """BCE against P(yes), early-stopped on held-out BCE: the deck is the
    ruler, so nothing about the fit is picked on it."""
    import torch
    F = torch.nn.functional
    dev = util.device()
    m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    X, S = torch.from_numpy(X).to(dev), torch.from_numpy(S).to(dev)
    Xv, Sv = torch.from_numpy(Xv).to(dev), torch.from_numpy(Sv).to(dev)
    best, state, stale, t0 = 1e9, None, 0, time.time()
    for ep in range(epochs):
        m.train()
        for b in torch.randperm(len(X), device=dev).split(bs):
            loss = F.binary_cross_entropy_with_logits(m(X[b]), S[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = F.binary_cross_entropy_with_logits(m(Xv), Sv).item()
        print(f"      epoch {ep:3d}: train {loss.item():.4f}  val {v:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        if v < best - 1e-5:
            best, stale = v, 0
            state = {k: t.detach().clone() for k, t in m.state_dict().items()}
        elif (stale := stale + 1) >= patience:
            break
    m.load_state_dict(state)
    return m.eval(), best


GRID = [(0, 0, 0.0), (1, 2048, 0.3), (1, 4096, 0.5), (2, 2048, 0.3), (2, 4096, 0.5)]


def mlp(db, arms=None, out=None):
    """Entry 101's seventh read: the student's capacity. A grid of MLP heads
    (linear skip + 1-2 hidden layers) on the same 50k P(yes) rows as `fit`'s
    vlm arm; depth 0 is that linear arm refit by the same loop, the control.
    The last 10% of the md5-ordered rows is the early-stopping slice. `arms`
    is {name: (transform of the raw vectors, (depth, width, dropout))}."""
    import torch
    from pad import suspects
    lids, X, _, S = labels(db)
    out = out or (MLP if arms is None else ABL)
    arms = arms or {f"d{g[0]}" + (f"w{g[1]}" if g[0] else ""): (None, g) for g in GRID}
    cut = len(X) * 9 // 10
    rows = [r for r in judged(db) if r[1] in set(load_vocab(wide=True))]
    cards = {i: c for i, _, _, c in rows}
    vec = suspects.vectors(db, list(cards))
    have = [i for i in cards if i in vec]
    D = np.stack([vec[i] for i in have])
    col = {w: j for j, w in enumerate(load_vocab(wide=True))}
    Z, val = {}, {}
    for a, (f, (depth, width, drop)) in arms.items():
        if isinstance(f, dict):     # another tower's vectors, by image id
            Xa, Da = np.stack([f[i] for i in lids]), np.stack([f[i] for i in have])
        else:
            Xa, Da = (X, D) if f is None else (f(X), f(D))
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
        Xs = ((Xa - mu) / sd).astype(np.float32)
        print(f"  {a} dropout {drop}", flush=True)
        torch.manual_seed(0)
        m, val[a] = train(net(depth, width, drop, out=S.shape[1]), Xs[:cut], S[:cut], Xs[cut:], S[cut:])
        with torch.no_grad():
            Z[a] = m(torch.from_numpy(((Da - mu) / sd).astype(np.float32))
                     .to(next(m.parameters()).device)).cpu().numpy()
    np.savez(out, ids=np.array(have), **Z)
    for k, i in enumerate(have):
        cards[i]["mlp"] = {a: Z[a][k] for a in Z}
    res = {a: pairs(rows, lambda n, c, a=a: float(c["mlp"][a][col[n]]) if "mlp" in c else 0.0)
           for a in Z}
    for a, (v, k, lo, hi, _) in res.items():
        print(f"  {a:14s} val BCE {val[a]:.4f}  same-noun pairs {v:.3f} [{lo:.3f}, {hi:.3f}] of {k}")
    base = next(iter(res))
    for a in res:
        ref = a.split("/")[0] + "/full" if "/" in a else base
        if a != ref and ref in res:
            d = res[a][4] - res[ref][4]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            print(f"  {a} - {ref}: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")


ABL = SCRATCH / "content_distill-ablate.npz"
STYLE = ("colour", "medium", "dither", "aa", "bg")


def ablate(db, only=None):
    """Is the content read independent of the style flats? The same heads on
    the vectors with § 14ff's colour/medium/dither/aa/bg bases projected out,
    with a random orthonormal removal at matched rank as the control (any
    removal costs something), and on the style span alone against a random
    span of the same rank (any span carries some content)."""
    import colour_axes as ca
    z = np.load(dbmod.STORE / "axes" / "v1.npz")
    meta = json.loads((dbmod.STORE / "axes" / "v1.json").read_text())
    B = {k: z[k][:meta[k].get("rank") or len(z[k])] for k in STYLE}
    Q = np.linalg.qr(np.vstack(list(B.values())).T)[0].T
    R = np.linalg.qr(np.random.default_rng(0).standard_normal((1152, len(Q))))[0].T
    print("ranks " + ", ".join(f"{k} {len(b)}" for k, b in B.items()) + f"; joint {len(Q)}", flush=True)
    tf = {"full": None, "-style": lambda V: ca.drop(V, Q), "-random": lambda V: ca.drop(V, R),
          "only-style": lambda V: ca.keep(V, Q), "only-random": lambda V: ca.keep(V, R)}
    tf |= {f"-{k}": (lambda V, b=b: ca.drop(V, b)) for k, b in B.items()}
    heads = {"lin": (0, 0, 0.0), "mlp": (1, 4096, 0.5)}
    tf = {t: f for t, f in tf.items() if not only or t in only.split(",")}
    mlp(db, {f"{h}/{t}": (f, g) for h, g in heads.items() for t, f in tf.items()})


def tower(db, name):
    """The fine-tune's gate (pad finetune --content): the same lin and mlp heads
    on the 50k rows and the deck re-embedded by `name`'s tower, paired against
    the stored vectors. Nothing here is picked on the deck. An image the tower
    cannot decode keeps its stored vector, and the count is printed."""
    from pad import embed
    from pad import suspects
    lids, X, _, _ = labels(db)
    cards = [r[0] for r in judged(db)]
    ids = list(dict.fromkeys(map(int, [*lids, *cards])))  # lids are numpy int64; psycopg refuses a mixed list
    key = SCRATCH / f"content_distill-tower-{name}.npz"
    if key.exists():
        z = np.load(key)
        got = dict(zip(z["ids"].tolist(), z["V"]))
    else:
        path = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images WHERE id = ANY(?)",
                               (ids,)).fetchall())
        by, got, t0 = {p: i for i, p in path.items()}, {}, time.time()
        for chunk, V in embed.image_batches([path[i] for i in ids if i in path], model_name=name):
            got.update({by[p]: v for p, v in zip(chunk, V)})
            if len(got) % 4096 < len(chunk):
                print(f"  embedded {len(got):,}/{len(ids):,} ({len(got) / (time.time() - t0):.0f} img/s)",
                      flush=True)
        np.savez(key, ids=np.array(list(got)), V=np.stack(list(got.values())))
    stored = dict(zip(lids, X)) | suspects.vectors(db, cards)
    miss = [i for i in ids if i not in got]
    print(f"  {len(miss)} of {len(ids):,} kept their stored vector", flush=True)
    got |= {i: stored[i] for i in miss if i in stored}
    mlp(db, {"lin/full": (None, (0, 0, 0.0)), "mlp/full": (None, (1, 4096, 0.5)),
             "lin/tuned": (got, (0, 0, 0.0)), "mlp/tuned": (got, (1, 4096, 0.5))})


def textnouns(db, name="pixel_nouns"):
    """Entry 110: the text tower tuned on P(yes) (finetune.train_nouns, trained
    here first if its directory is missing), scored zero-shot on the deck
    against siglip2's and `pixel`'s text towers, on the stored vectors. Split
    by finetune.noun_split: `test` nouns were never a noun target, so they are
    the open-vocabulary read; `train` nouns say how near zero-shot comes to the
    vlm head that was fit on them (OUT), which is the in-vocabulary ceiling."""
    from pad import embed, finetune, suspects
    V = load_vocab(wide=True)
    if not Path(embed.IMAGE_MODELS[name][0]).exists():
        t0 = time.time()
        for done, steps, loss, m in finetune.train_nouns(
                db, SCRATCH / "content_distill-data.npz", "probes/content_vocab.json"):
            if m:
                print(f"  step {done}/{steps}  capAUC {m[0]:.4f}  tagAUC {m[1]:.4f}"
                      f"  held BCE train-nouns {m[2]:.5f} select-nouns {m[3]:.5f}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)
            elif done % 50 == 0:
                print(f"  step {done}/{steps}  noun {loss[0]:.5f}  caption {loss[1]:.3f}", flush=True)
        import torch
        torch.cuda.empty_cache()
    split = dict(zip(V, finetune.noun_split(V)))
    rows = [r for r in judged(db) if r[1] in split]
    vec = suspects.vectors(db, list({r[0] for r in rows}))
    rows = [r for r in rows if r[0] in vec]
    ids = list({r[0] for r in rows})
    pos = {i: k for k, i in enumerate(ids)}
    X = np.stack([vec[i] for i in ids])
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    col = {w: j for j, w in enumerate(V)}
    prompts = [finetune.NOUN_TEMPLATE.format(w) for w in V]
    Z = {t: Xn @ embed.query_text(prompts, t).T for t in ("siglip2", "pixel", name)}
    h = np.load(OUT)
    Z["head"] = X @ h["vlm_W"] + h["vlm_b"]
    for sub, keep in (("all", {0, 1, 2}), ("test", {0}), ("train", {2})):
        rs = [r for r in rows if split[r[1]] in keep]
        res = {}
        for a in Z:
            sc = {(r[0], r[1]): float(Z[a][pos[r[0]], col[r[1]]]) for r in rs}
            res[a] = pairs([(i, n, ok, (i, n)) for i, n, ok, _ in rs], lambda n, c, sc=sc: sc[c])
        print(f"  {sub} nouns ({len({r[1] for r in rs})} on the deck):")
        for a, (v, k, lo, hi, _) in res.items():
            print(f"    {a:12s} same-noun pairs {v:.3f} [{lo:.3f}, {hi:.3f}] of {k}")
        for a, b in ((name, "pixel"), (name, "siglip2"), (name, "head")):
            d = res[a][4] - res[b][4]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            print(f"    {a} - {b}: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")


def verify(db):
    """The teacher at score time: the P(yes) head ranks all of V per image and
    only its top k get qwen3-vl's P(yes) added, simulated from the yes/no
    answers already on file. Cards with no answers are dropped from every arm."""
    import content_chips as cc
    ch.HEADS, ch.ARMS = OUT, ("vlm", "head")
    got = json.loads(cv.out("yesno-img").read_text())
    wide = set(load_vocab(wide=True))
    rows = [r for r in judged(db) if r[1] in wide and r[1] in got.get(str(r[0]), {}).get("yes", {})]
    S = cc.heads(db, rows)
    col = cc.HEADCOL
    img = {id(r[3]): str(r[0]) for r in rows}

    def rank(c, n):
        z = c["heads"]["vlm"]
        return int((z > z[col[n]]).sum())

    # w=4 is the weight picked for head:plain in 60ff29f, carried over unrefit
    def blend(k, w=4):
        return lambda n, c: S["head:vlm"](n, c) + (
            w * got[img[id(c)]]["yes"][n] if "heads" in c and rank(c, n) < k else 0.0)
    arms = {"head": S["head:vlm"], "yes": lambda n, c: got[img[id(c)]]["yes"][n]}
    arms.update({f"k={k}": blend(k) for k in (5, 10, 20, 50, 100, 10**6)})
    res = {a: pairs(rows, f) for a, f in arms.items()}
    print(f"{len({r[0] for r in rows})} cards, {len(rows)} chips")
    for a, (v, n, lo, hi, _) in res.items():
        print(f"  {a:9s} {v:.3f} [{lo:.3f}, {hi:.3f}] of {n}")
    for a in res:
        if a != "head":
            d = res[a][4] - res["head"][4]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            print(f"  {a} - head: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")


GAP = SCRATCH / "content_distill-gap.npz"


def gap(db):
    """Entry 115: where the 0.035 between the MLP head and qwen3-vl sits. Two
    tallies over the same deck chips. Per same-noun (present, absent) pair - the
    unit the AUC counts - which scorer orders it right; the teacher-only minus
    head-only share is the gap itself, so the four cells decompose it exactly.
    And per chip, as the entry wrote it: each scorer cut at the one threshold
    that maximises its own deck accuracy (the cut is picked on the deck, which
    flatters both alike). Shared errors are where the owner and the teacher
    disagree and the head copied the teacher: a label limit, 108's ground."""
    from collections import Counter
    got = json.loads(cv.out("yesno-img").read_text())
    if not GAP.exists():
        mlp(db, {"mlp": (None, (1, 4096, 0.5))}, out=GAP)
    z = np.load(GAP)
    Z = dict(zip(z["ids"].tolist(), z["mlp"]))
    col = {w: j for j, w in enumerate(load_vocab(wide=True))}
    rows = [(i, n, ok) for i, n, ok, _ in judged(db)
            if n in col and i in Z and n in got.get(str(i), {}).get("yes", {})]
    T = {(i, n): got[str(i)]["yes"][n] for i, n, _ in rows}
    H = {(i, n): float(Z[i][col[n]]) for i, n, _ in rows}
    imgs = sorted({r[0] for r in rows})
    print(f"{len(imgs)} cards, {len(rows)} chips, {sum(r[2] for r in rows)} present")

    by = {}
    for i, n, ok in rows:
        by.setdefault(n, ([], []))[0 if ok else 1].append(i)

    def right(S, n, a, b):
        return (S[a, n] > S[b, n]) + 0.5 * (S[a, n] == S[b, n])

    def cells(w):
        c = np.zeros(4)   # both, teacher only, head only, neither
        for n, (P, N) in by.items():
            for a in P:
                for b in N:
                    k = w.get(a, 0) * w.get(b, 0)
                    if k:
                        t, h = right(T, n, a, b), right(H, n, a, b)
                        c += k * np.array([t * h, t * (1 - h), (1 - t) * h, (1 - t) * (1 - h)])
        return c / c.sum()

    def cut(S):
        y = np.array([ok for *_, ok in rows])
        s = np.array([S[i, n] for i, n, _ in rows])
        best = max(np.unique(s), key=lambda th: ((s >= th) == y).mean())
        return {(i, n): (S[i, n] >= best) == ok for i, n, ok in rows}, best, ((s >= best) == y).mean()

    Tc, tth, tacc = cut(T)
    Hc, hth, hacc = cut(H)

    def chips(w):
        c = np.zeros(4)
        for i, n, _ in rows:
            t, h = Tc[i, n], Hc[i, n]
            c += w.get(i, 0) * np.array([t and h, t and not h, h and not t, not t and not h])
        return c / c.sum()

    rng = np.random.default_rng(0)
    for what, f in (("same-noun pairs", cells), ("chips", chips)):
        v = f({i: 1 for i in imgs})
        bs = np.array([f(Counter(rng.choice(imgs, len(imgs)))) for _ in range(300)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        d = bs[:, 1] - bs[:, 2]
        print(f"  {what}:" + "".join(f"  {k} {v[j]:.3f} [{lo[j]:.3f}, {hi[j]:.3f}]" for j, k in
                                      enumerate(("both right", "teacher only", "head only", "both wrong"))))
        print(f"    teacher only - head only {v[1] - v[2]:+.3f} [{np.percentile(d, 2.5):+.3f},"
              f" {np.percentile(d, 97.5):+.3f}]; both wrong / teacher only {v[3] / v[1]:.2f}"
              f" [{np.percentile(bs[:, 3] / bs[:, 1], 2.5):.2f}, {np.percentile(bs[:, 3] / bs[:, 1], 97.5):.2f}]")
    print(f"  cuts: teacher P(yes) >= {tth:.3f} acc {tacc:.3f}; head logit >= {hth:.2f} acc {hacc:.3f}")


def combine(db):
    """Entry 108 as it has to be measured: a per-noun bias and scale cannot
    reorder a same-noun pair, so the pair yardstick is blind to them by
    construction. What can move it is a combiner over signals the corpus has
    for every image - the MLP head's logit (`gap`'s fit), which captioners
    named the noun, wd's probability - fit on the owner's chips, scored out of
    fold with image-grouped 5-fold CV, paired against the head alone. On the
    cards qwen3-vl was asked about, the same with its P(yes) added (the
    score-time teacher; it cannot run corpus-wide)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    import content_chips as cc
    got = json.loads(cv.out("yesno-img").read_text())
    if not GAP.exists():
        gap(db)
    z = np.load(GAP)
    Z = dict(zip(z["ids"].tolist(), z["mlp"]))
    col = {w: j for j, w in enumerate(load_vocab(wide=True))}
    rows = [r for r in judged(db) if r[1] in col and r[0] in Z]

    def feats(i, n, c, teacher):
        lg = lambda p: np.log((p + 1e-3) / (1 - p + 1e-3))
        f = [Z[i][col[n]], lg(c.get("wd", {}).get(n, 0.0))]
        f += [float(n in c.get("cap", {}).get(m, ())) for m in cc.SOURCES]
        return f + ([lg(got[str(i)]["yes"][n])] if teacher else [])

    def oof(rows, teacher):
        F = np.array([feats(i, n, c, teacher) for i, n, _, c in rows])
        y = np.array([ok for _, _, ok, _ in rows])
        g = np.array([i for i, *_ in rows])
        out = np.zeros(len(rows))
        for tr, te in GroupKFold(5).split(F, y, g):
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
            m = LogisticRegression(C=1.0, max_iter=1000).fit((F[tr] - mu) / sd, y[tr])
            out[te] = m.decision_function((F[te] - mu) / sd)
        return {(i, n): s for (i, n, _, _), s in zip(rows, out)}

    def report(rows, arms):
        res = {a: pairs(rows, lambda n, c, f=f, a=a: f[c["_id"], n]) for a, f in arms.items()}
        print(f"  {len({r[0] for r in rows})} cards, {len(rows)} chips")
        for a, (v, k, lo, hi, _) in res.items():
            print(f"    {a:16s} {v:.3f} [{lo:.3f}, {hi:.3f}] of {k}")
        for a, b in [(a, "head") for a in list(res)[1:]] + [("combiner+teacher", "teacher")]:
            if a in res:
                d = res[a][4] - res[b][4]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                print(f"    {a} - {b}: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")

    for i, _, _, c in rows:
        c["_id"] = i
    head = {(i, n): float(Z[i][col[n]]) for i, n, _, _ in rows}
    print("all cards (no teacher)")
    report(rows, {"head": head, "combiner": oof(rows, False)})
    asked = [r for r in rows if r[1] in got.get(str(r[0]), {}).get("yes", {})]
    print("cards qwen3-vl was asked about")
    report(asked, {"head": head, "combiner": oof(asked, False),
                   "teacher": {(i, n): got[str(i)]["yes"][n] for i, n, _, _ in asked},
                   "combiner+teacher": oof(asked, True)})


def search(db, n=5000):
    """Entry 111: does `pad search` read free text better through
    emb_pixel_nouns's text tower? finetune.HELD_OUT rows with a merged caption
    (no fine-tune trained on them), md5-ordered; each caption ranks its own
    image among the n stored emb_image vectors (1,436 held rows had a merged
    caption on 2026-10-02, so n is that). Twice: the whole caption, and
    its first noun phrase as a typed query. Paired bootstrap over rows."""
    import spacy
    from pad import embed, finetune, suspects
    rows = db.execute(
        "SELECT c.image_id, c.text FROM captions c JOIN images i ON i.id = c.image_id"
        f" WHERE c.model = 'merged' AND c.text <> '' AND i.id IN ({finetune.HELD_OUT})"
        " ORDER BY md5(i.id::text)").fetchall()
    vec = suspects.vectors(db, [r[0] for r in rows[:int(n) * 2]])
    rows = [r for r in rows if r[0] in vec][:int(n)]
    X = np.stack([vec[i] for i, _ in rows]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    # the first chunk is mostly the captioner's opener ("A pixelated depiction"),
    # so the typed query is the first chunk whose head is a content noun
    V = set(load_vocab(wide=True))
    first = [next((c.text for c in d.noun_chunks if c.root.lemma_.lower() in V), None)
             for d in nlp.pipe(t for _, t in rows)]
    keep = [k for k, f in enumerate(first) if f]
    rows, first, X = [rows[k] for k in keep], [first[k] for k in keep], X[keep]
    print(f"{len(rows):,} held rows; e.g. {rows[0][1][:80]!r} -> {first[0]!r}", flush=True)
    rng = np.random.default_rng(0)
    B = [rng.integers(0, len(rows), len(rows)) for _ in range(1000)]
    for what, texts in (("caption", [t for _, t in rows]), ("first noun phrase", first)):
        M = {}
        for name in ("siglip2", "pixel", "pixel_nouns"):
            Q = embed.query_text(texts, name)
            S = Q @ X.T
            r = (S > np.diag(S)[:, None]).sum(1)      # images ranked above its own
            M[name] = {"r@1": r < 1, "r@10": r < 10, "mrr": 1 / (r + 1)}
        print(f"  {what}:")
        for name, m in M.items():
            line = "  ".join(f"{k} {v.mean():.3f}" for k, v in m.items())
            if name != "siglip2":
                for k, v in m.items():
                    d = v.astype(float) - M["siglip2"][k]
                    lo, hi = np.percentile([d[b].mean() for b in B], [2.5, 97.5])
                    line += f"  d{k} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            print(f"    {name:12s} {line}", flush=True)


if __name__ == "__main__":
    {"ask": ask, "fit": fit, "deck": deck, "verify": verify, "mlp": mlp, "ablate": ablate,
     "tower": tower, "textnouns": textnouns, "gap": gap, "combine": combine, "search": search}[sys.argv[1]](dbmod.connect(), *sys.argv[2:])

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


def fit(db):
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
    X, Y, S = X[ok], Y[ok], S[ok]
    asked = sum(len(got[i]) for i in ids)
    flip = ((S > 0.5) != (Y > 0.5)).sum()
    print(f"{len(X):,} rows, {asked:,} asked; P(yes) disagrees with the caption on {flip:,}"
          f" ({(S[Y > 0] < 0.5).sum():,} caption nouns denied, {((S > 0.5) & (Y == 0)).sum():,} added)",
          flush=True)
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


if __name__ == "__main__":
    {"ask": ask, "fit": fit, "deck": deck, "verify": verify}[sys.argv[1]](dbmod.connect())

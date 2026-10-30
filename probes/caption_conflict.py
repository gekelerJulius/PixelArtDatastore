"""How often does a prompt's title name a different subject from the description under it? (owner, 2026-10-30: the
DUO bench's prompt misses looked like contradictory captions.) Two places a title meets a description:

    bench     scene128_retr: the qwen3-vl title plus the florence2 description of a *retrieved* pool image
              (plan_prompts.py retrieve), so a conflict there is built in, not a caption error
    train     iris_caption's PLAN=0.5: the qwen3-vl title plus the same image's own florence2 description

The subject is a text's first noun from the noun head's 2,000-word vocabulary, containers and participles skipped.
A description agrees when the title's subject is in its first sentence, equal or one the other's WordNet hypernym
under the commonest sense (same()). The noun head's tags on the stored vector (nouns:v1, precision 0.877, § 14jd)
are the image's own witness: which of the two subjects the image carries.

2026-10-30: bench scene128_retr disagrees 0.696 [0.607, 0.775] of 125 (a neighbour's florence2, built in); the
training's own florence2 0.512 [0.493, 0.531] of 2,614 - so PLAN keeps florence2 on about half the rows and gives
the rest the image's noun tags (plan()).

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/caption_conflict.py
"""
import json
import os
import re
from functools import lru_cache

import numpy as np

N = int(os.environ.get("N", "3000"))
CONTAINERS = set("image picture illustration art artwork pixel style screenshot scene sheet panel view background "
                 "game graphic drawing design depiction character figure sprite icon".split())


@lru_cache(None)
def syn(w):
    from nltk.corpus import wordnet as wn
    return tuple(wn.synsets(w, "n")[:1])  # the commonest sense: dog.n.03 is "a man", so with three dog matched person


@lru_cache(None)
def up(w):
    """w's noun senses and every hypernym above them"""
    return frozenset(syn(w)) | {h for s in syn(w) for h in s.closure(lambda x: x.hypernyms())}


def same(a, b):
    """Equal, or one names a kind of the other (pigeon/bird, girl/person). Not wup >= 0.85, § 14hs's scorer:
    that passes siblings, and dog/cat is exactly the contradiction this has to catch."""
    return a == b or bool(set(syn(a)) & up(b)) or bool(set(syn(b)) & up(a))


@lru_cache(None)
def verbish(w):
    """'smiling', 'floating', 'ruined' sit in the vocabulary but read as participles; 'building', 'painting' do not.
    No POS tagger here (nltk's data is not installed), so: an -ing/-ed word with a verb among its first senses."""
    from nltk.corpus import wordnet as wn
    return w.endswith(("ing", "ed")) and any(x.pos() == "v" for x in wn.synsets(w)[:4])


def nouns(text, vocab):
    out = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if verbish(w):
            continue
        for f in (w, w[:-1] if w.endswith("s") else None, w[:-2] if w.endswith("es") else None):
            if f and f in vocab and f not in CONTAINERS:
                out.append(f)
                break
    return out


def compare(title, desc, tags, vocab):
    """-> (agree, title subject in tags, description subject in tags) or None when either has no noun"""
    t, d = nouns(title, vocab), nouns(desc, vocab)
    if not t or not d:
        return None
    # florence2 names its subject in its first sentence ("The image is a pixel art illustration of X ..."); a match
    # anywhere in 94 words let a mermaid description through on one passing "nebula"
    head = nouns(re.split(r"(?<=[.!?])\s", desc.strip(), maxsplit=1)[0], vocab) or d
    # one way only: the title is the must, so its subject has to be in the description; the reverse also passed a
    # fish description under a dog title because 'wave' matched the title's puddle
    agree = any(same(t[0], x) for x in head)
    seen = (lambda s: any(same(s, x) for x in tags)) if tags is not None else (lambda s: None)
    return agree, seen(t[0]), seen(d[0]), t[0], d[0]


def agrees(title, desc, vocab):
    """False also when either text names no vocabulary noun: an unverifiable description is not kept"""
    g = compare(title, desc, None, vocab)
    return bool(g and g[0])


def ranked_tags(X, k=12):
    """The noun head's tags (P(yes) >= nouns.CUT) per row of X, likeliest first, containers dropped, at most k"""
    from scipy.special import expit

    from pad import nouns as nh
    h = nh.head()
    P = expit(X @ h["W"] + h["b"])
    out = []
    for p in P:
        idx = [j for j in np.argsort(-p) if p[j] >= nh.CUT and h["vocab"][j] not in CONTAINERS][:k]
        out.append([str(h["vocab"][j]) for j in idx])
    return out


def plan(title, f2, tags, vocab):
    """The second paragraph (owner, 2026-10-30, A + B): florence2 names the subject at 0.51 to qwen3-vl's 0.73
    (§ 14hu) and 27% of its descriptions name another subject than the title, so it is kept only where it agrees;
    elsewhere the image's own noun tags (precision 0.877, § 14jd), which carry the scene's contents but no layout.
    ponytail: subject agreement only - a florence2 that agrees on the subject can still invent a side object;
    the per-noun filter of todo/140 (head + judge) is the upgrade, a fresh qwen3-vl description the lever after it."""
    if f2 and agrees(title, f2, vocab):
        return " ".join(f2.split())
    return f"It shows {', '.join(tags)}." if tags else None


def report(name, got, ex):
    got = [g for g in got if g is not None]
    a = np.array([g[0] for g in got])
    from pad import util
    lo, hi = util.ci(int((~a).sum()), len(a))
    print(f"{name}: {len(got)} rows, title/description subjects disagree {(~a).mean():.3f} [{lo:.3f}, {hi:.3f}]")
    if got[0][1] is not None:
        dis = [g for g in got if not g[0]]
        for k, lab in ((1, "title's subject"), (2, "description's subject")):
            print(f"  on disagreeing rows the image's tags carry the {lab}: {np.mean([g[k] for g in dis]):.3f}"
                  f"  (agreeing rows {np.mean([g[k] for g in got if g[0]]):.3f})")
    for e in ex[:6]:
        print(f"    {e}")


def main():
    from pad import db, nouns as nh
    vocab = set(nh.head()["vocab"].tolist())
    P = json.load(open("scratchpad/scene128_retr/prompts.json"))
    got, ex = [], []
    for p in P:
        title, desc = p[0].split("\n\n")[:2]
        g = compare(title, desc, None, vocab)
        got.append(g)
        if g and not g[0]:
            ex.append(f"{g[3]!r} vs {g[4]!r}")
    report("bench scene128_retr", got, ex)

    conn = db.connect()
    pool = json.load(open("scratchpad/iris_caption/ids_128_512_4.json"))
    ids = [int(i) for i in np.random.default_rng(0).choice(pool, min(N, len(pool)), replace=False)]
    cap = {m: dict(conn.execute("SELECT image_id, text FROM captions WHERE model = ? AND image_id = ANY(?)",
                                (m, ids)).fetchall()) for m in ("qwen3-vl", "florence2")}
    tags = {}
    for i, t in conn.execute("SELECT image_id, tag FROM image_tags WHERE source = ? AND image_id = ANY(?)",
                             (nh.SOURCE, ids)).fetchall():
        tags.setdefault(i, []).append(t)
    got, ex = [], []
    for i in ids:
        if i in cap["qwen3-vl"] and i in cap["florence2"]:
            g = compare(cap["qwen3-vl"][i].split("\n\n")[0], cap["florence2"][i], tags.get(i, []), vocab)
            got.append(g)
            if g and not g[0]:
                ex.append(f"{i}: {g[3]!r} vs {g[4]!r}  tags {tags.get(i, [])[:8]}")
    report("train PLAN (own florence2)", got, ex)


if __name__ == "__main__":
    main()

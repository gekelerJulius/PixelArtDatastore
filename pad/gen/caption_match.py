"""Whether a title and a description name the same subject, and the noun head's tags as the image's own witness.
A florence2 description puts another subject under 27% of qwen3-vl titles (probes/caption_conflict.py measures it),
so the trainer keeps a description only where it agrees.

The subject is a text's first noun from the noun head's 2,000-word vocabulary, containers and participles skipped.
A description agrees when the title's subject is in its first sentence, equal or one the other's WordNet hypernym
under the commonest sense (same())."""
import re
from functools import lru_cache

import numpy as np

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
    """-> (agree, title subject in tags, description subject in tags, title subject, description subject), or None
    when either text has no noun"""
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


def agrees_any(desc, titles, tags, vocab):
    """florence2 kept when any other source vouches for it (owner, 2026-11-14): a title's subject in its head, or its
    own subject among the image's noun tags. On 20k of l4d2's rows without v1's qwen3-vl this keeps 0.686 of florence2
    against the qwen3-vl title's 0.126; where qwen3-vl exists, what the author title admits agrees with it 0.784, the
    tags 0.577, against 0.434 for florence2 at large (qwen3-vl's test is one-way, so that is a floor, not precision)."""
    if any(t and agrees(t, desc, vocab) for t in titles):
        return True
    h = nouns(re.split(r"(?<=[.!?])\s", desc.strip(), maxsplit=1)[0], vocab) or nouns(desc, vocab)
    return bool(h and tags) and any(same(h[0], x) for x in tags)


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

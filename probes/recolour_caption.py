"""Entry 17: can a recolour borrow its family rep's merged caption, with only
the colour words rewritten?

A proved recolour (`variants.relation`) carries every pixel of the rep to one
colour of the member, so the colour change is exact, not estimated: per rep
colour, the member colour at the same pixels and its share of the opaque
drawing. Both are named off the XKCD survey (the words people use, nearest in
Lab), and qwen3-vl, text only, rewrites the rep's caption with that list.

Sample: live non-rep members of a `variant` family whose rep *and* themselves
hold a `merged` caption (521 on 2026-10-04) - the member's own merge is the
reference arm. Three arms per member: the rep's caption as it is, rewritten,
and the member's own.

Two scorers, because each is blind somewhere:
  pick   SigLIP2: cos(caption, member) > cos(caption, rep), on the stored
         `emb_image` vectors - does the caption say *which* of the two it is.
         The text tower truncates at 64 tokens, so a colour named late is
         invisible to it.
  f1     colour-word F1 against the member's own merge - no truncation, but
         the reference is one captioner's wording.
Paired bootstrap over families (members of one family share a rep).

    .venv/bin/python probes/recolour_caption.py prep     # CPU: sample + colour maps
    .venv/bin/python probes/recolour_caption.py rewrite  # qwen3-vl, needs the card
    .venv/bin/python probes/recolour_caption.py score    # SigLIP2 text tower
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from pad import attrs, db as padb, util, variants

OUT = Path(__file__).with_suffix(".json")
SEED = 0

PROMPT = """Below is a caption written for a pixel-art image. A second image is \
the same drawing with its colours changed as listed (old colour -> new colour, \
share of the drawing's pixels). Rewrite the caption so it describes the second \
image: change only the colour words that the list contradicts, and keep every \
other word as it is. If no colour word is affected, return the caption \
unchanged. Return only the caption.

Colour changes:
{changes}

Caption:
{caption}"""


BASIC = ("red", "dark red", "maroon", "orange", "yellow", "gold", "green",
         "dark green", "light green", "olive", "teal", "cyan", "blue", "dark blue",
         "light blue", "navy blue", "purple", "violet", "lavender", "pink",
         "magenta", "brown", "dark brown", "tan", "beige", "cream", "peach",
         "black", "white", "grey", "dark grey", "light grey")


def _names():
    import cv2
    from matplotlib.colors import XKCD_COLORS, to_rgb
    # The full survey names a slate-grey -> french-blue shift "lichen" and
    # "dusk", which no caption says, and turns every shade nudge into a change.
    # These are the survey's points for the words captioners write.
    names = [n for n in BASIC if "xkcd:" + n in XKCD_COLORS]
    rgb = np.array([to_rgb(XKCD_COLORS["xkcd:" + n]) for n in names], np.float32)
    lab = cv2.cvtColor(rgb[None], cv2.COLOR_RGB2Lab)[0]
    return names, lab


def name_of(rgb, _cache={}):
    """XKCD names for uint8 RGB rows, nearest in Lab (opencv's float Lab)."""
    import cv2
    if not _cache:
        _cache["n"], _cache["lab"] = _names()
    lab = cv2.cvtColor((rgb.astype(np.float32) / 255)[None], cv2.COLOR_RGB2Lab)[0]
    d = ((lab[:, None] - _cache["lab"][None]) ** 2).sum(-1)
    return [_cache["n"][i] for i in d.argmin(1)]


def changes(rep_path, mem_path, top=8, floor=0.02):
    """[(old name, new name, share)] for the colour words a recolour changes,
    or None when the pair no longer proves as a recolour."""
    A, B = variants._rgba(rep_path), variants._rgba(mem_path)
    if A is None or B is None:
        return None
    if A.shape != B.shape:
        A, B = variants._unscale(A, B)
        if A is None:
            return None
    # alpha is not a colour: only pixels the rep actually draws count
    m = A[..., 3].ravel() > 0
    fa = A.reshape(-1, 4)[m][:, :3]
    fb = B.reshape(-1, 4)[m][:, :3]
    if not len(fa):
        return None
    pairs, n = np.unique(np.hstack([fa, fb]), axis=0, return_counts=True)
    na, nb = name_of(pairs[:, :3]), name_of(pairs[:, 3:])
    share = {}
    for a, b, k in zip(na, nb, n):
        if a != b:
            share[(a, b)] = share.get((a, b), 0) + k / len(fa)
    got = sorted(((a, b, s) for (a, b), s in share.items() if s >= floor),
                 key=lambda x: -x[2])
    return got[:top]


def prep():
    d = padb.connect()
    rows = d.execute(
        "SELECT m.image_id, g.rep, g.id,"
        "       coalesce(i.clean_path, i.path), coalesce(r.clean_path, r.path),"
        "       cm.text, cr.text"
        "  FROM membership m JOIN groups g ON g.id = m.group_id"
        "  JOIN images i ON i.id = m.image_id JOIN images r ON r.id = g.rep"
        "  JOIN captions cm ON cm.image_id = m.image_id AND cm.model = 'merged'"
        "  JOIN captions cr ON cr.image_id = g.rep AND cr.model = 'merged'"
        " WHERE g.kind = 'variant' AND i.state = 'live' AND m.image_id <> g.rep"
        " ORDER BY m.image_id").fetchall()
    print(f"{len(rows)} members with both merges", flush=True)
    out = []
    for k, (mid, rid, fam, mp, rp, mtext, rtext) in enumerate(rows):
        ch = changes(rp, mp)
        if ch is not None:
            out.append(dict(id=mid, rep=rid, family=fam, member_caption=mtext,
                            rep_caption=rtext, changes=ch))
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(rows)}", flush=True)
    print(f"{len(out)} proved and mapped, {sum(not r['changes'] for r in out)}"
          " with no colour-name change", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)


def rewrite():
    rows = json.load(open(OUT))

    def one(r):
        if not r["changes"]:
            return r["rep_caption"]
        lines = "\n".join(f"- {a} -> {b} ({s:.0%})" for a, b, s in r["changes"])
        return attrs.ask(PROMPT.format(changes=lines, caption=r["rep_caption"]),
                         schema=None, max_tokens=400).strip()

    import time
    t = time.time()
    for k, (r, text) in enumerate(zip(rows, util.tmap(one, rows, workers=attrs.PARALLEL))):
        r["rewritten"] = text
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(rows)} ({(k + 1) / (time.time() - t) * 60:.0f}/min)",
                  flush=True)
    print(f"{len(rows)} rewritten in {time.time() - t:.0f}s", flush=True)
    json.dump(rows, open(OUT, "w"), indent=1)


COLOUR_WORDS = None


def colour_words(text):
    global COLOUR_WORDS
    if COLOUR_WORDS is None:
        # the basic terms and every single-word XKCD name
        COLOUR_WORDS = {w for n in _names()[0] for w in n.split()} | {
            "grey", "gray", "golden", "silver"}
        COLOUR_WORDS -= {"dark", "light", "pale", "bright", "deep", "dull", "pastel",
                         "medium", "very", "dirty", "faded", "dusty", "pure", "true",
                         "electric", "neon", "hot", "soft", "muted", "warm", "cool",
                         "ugly", "baby", "off", "military", "royal", "sea", "sky",
                         "night", "ice", "sand", "stone", "earth", "camo", "light"}
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w in COLOUR_WORDS}


def f1(a, ref):
    if not a and not ref:
        return 1.0
    tp = len(a & ref)
    return 2 * tp / (len(a) + len(ref)) if (a or ref) else 0.0


def score():
    from pad import embed
    rows = [r for r in json.load(open(OUT)) if "rewritten" in r]
    d = padb.connect()
    ids = sorted({r["id"] for r in rows} | {r["rep"] for r in rows})
    from pad import dupes
    vi, vv = dupes.vectors(d, where=f"image_id IN ({','.join(map(str, ids))})",
                           device="cpu")
    vec = dict(zip(vi.tolist(), vv.float().numpy()))
    rows = [r for r in rows if r["id"] in vec and r["rep"] in vec]
    arms = ("rep_caption", "rewritten", "member_caption")
    T = {a: embed.query_text([r[a] for r in rows]) for a in arms}
    M = np.stack([vec[r["id"]] for r in rows])
    R = np.stack([vec[r["rep"]] for r in rows])
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    pick = {a: ((T[a] * M).sum(1) > (T[a] * R).sum(1)).astype(float) for a in arms}
    ref = [colour_words(r["member_caption"]) for r in rows]
    cf1 = {a: np.array([f1(colour_words(r[a]), w) for r, w in zip(rows, ref)])
           for a in arms[:2]}
    changed = np.array([bool(r["changes"]) for r in rows])
    named = np.array([bool(colour_words(r["rep_caption"])) for r in rows])

    fam = np.array([r["family"] for r in rows])
    uf, inv = np.unique(fam, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uf))]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
             for _ in range(5000)]

    def ci(x, sel):
        x = x[sel]
        idx = np.flatnonzero(sel)
        pos = np.full(len(rows), -1)
        pos[idx] = np.arange(len(idx))
        bs = [x[pos[i][pos[i] >= 0]].mean() for i in draws if (pos[i] >= 0).any()]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for label, sel in (("all", np.ones(len(rows), bool)),
                       ("a colour name changed", changed),
                       ("changed, rep caption names a colour", changed & named)):
        print(f"\n{label} (n={sel.sum()}, families={len(set(fam[sel]))})")
        for a in arms:
            print(f"  pick {a:15s} {ci(pick[a], sel)}")
        print(f"  pick rewritten - rep_caption    {ci(pick['rewritten'] - pick['rep_caption'], sel)}")
        print(f"  pick rewritten - member_caption {ci(pick['rewritten'] - pick['member_caption'], sel)}")
        for a in arms[:2]:
            print(f"  f1   {a:15s} {ci(cf1[a], sel)}")
        print(f"  f1   rewritten - rep_caption    {ci(cf1['rewritten'] - cf1['rep_caption'], sel)}")


if __name__ == "__main__":
    {"prep": prep, "rewrite": rewrite, "score": score}[sys.argv[1]]()

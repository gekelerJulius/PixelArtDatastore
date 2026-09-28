"""Fit the content subspace positively, from captions, instead of by subtraction (TODO 81).

Today "content" is a complement: `emb_image` minus the colour axes (§ 14ed)
minus the medium head's span (§ 14ec). § 14ee is the first measurement that
shows what that costs - projecting colour out moved neighbour material
+0.005 [-0.027,+0.037] on a 0.464 base, flat, where the identical projection is
worth +0.2796 on recolour retrieval. A complement is not a definition.

The positive version needs no annotation. `captions.model='merged'` already
says what each image is *of*. Its first sentence is the subject (the rest is
layout, palette and style), and stripping the enumerable medium, colour and
viewpoint vocabulary from it (STOP below) leaves what the picture depicts.
Encode that with the SigLIP2 text tower `align` already runs and fit a
closed-form ridge map W: emb_image -> that text vector. The row space of W is
the part of the image vector that predicts what the image is of.

Colour words are stripped too (owner, 2026-09-27): the generator conditions on
palette as its own axis (§ 14ed), so a content basis that also predicts
"golden" is not the clean part it is meant to be. Whether it stayed out is
checked below, by its energy in the colour axes.

Two arms, the same target:

* **unweighted** - every caption counts once.
* **agreement** - each row weighted by how well the other captioners (florence2,
  qwen3-vl) and the author's title agree with the stripped merged caption,
  cosine in the *text* tower. The image cosine is deliberately not a term:
  it is cos(x, y) of the very pair the ridge maps between, so it upweights
  rows the stored vector already explains and mutes the small and abstract
  sprites where a caption could add something - and entry 102 has not measured
  whether SigLIP2 and the captioners fail on the same images.

Out of it: held-out cos per arm along a learning curve against the identity map
and shuffled targets, principal angles against colour+medium and against the
subtractive complement at matched rank, and two bases per arm - W's singular
vectors, the reduced-rank reading (`-rrr`) and its loadings (`-load`, see
main) - as
`<CACHE>-basis-<arm>.npy`, which probes/content_eval.py scores.

Fit and eval are split on `md5(id)`, so no image scores a map it trained. The
text tower wants the card (1.5M strings), so stop the pipeline first:

    ./gpu-job.sh content-ridge env PYTHONPATH=$PWD .venv/bin/python probes/content_ridge.py
"""
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

from pad import db as dbmod, embed, medium, suspects

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import colour_axes as ca  # noqa: E402
import medium_axes as ma  # noqa: E402

CACHE = os.environ.get("PAD_SCRATCH", "scratchpad") + "/content_ridge"
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
RANKS = (16, 64, 128, 256)
SIZES = (20_000, 80_000, 320_000)  # and all of the fit half
EVAL_N = 50_000
OTHERS = ("florence2", "qwen3-vl", "dataset")

# Medium/style, colour and viewpoint vocabulary: a word that names *what the
# picture is of* has to survive or the target is the thing being predicted from.
STOP = [
    r"pixel(?:ated|[- ]art)?", r"\d+[- ]?bit", r"sprite(?: sheet)?s?", r"tile ?sets?",
    r"low[- ]res(?:olution)?", r"high[- ]res(?:olution)?", r"retro",
    r"digital painting", r"oil painting", r"watercolou?r", r"concept art",
    r"vector illustration", r"flat illustration", r"3d render(?:ing)?", r"voxel",
    r"low[- ]poly", r"screenshot", r"render(?:ed|ing)?", r"dither(?:ed|ing)?",
    r"anti[- ]alias(?:ed|ing)?", r"isometric", r"mock ?up", r"upscaled",
    r"illustration", r"artwork", r"drawing", r"depiction", r"image", r"picture",
    r"video ?game", r"icon", r"emoji", r"photo(?:graph)?",
    r"cartoon(?:ish|y)?", r"anime", r"sketch", r"doodle", r"style[ds]?",
    r"minimalist(?:ic)?", r"simple", r"blocky", r"stylized", r"detailed",
    r"(?:subtle|soft|flat)?\s?shad(?:ed|ing|ows?)", r"textur(?:e|ed)", r"outlined?",
    r"highlights?", r"appears?", r"featuring", r"cent(?:er|re)(?:ed)?",
    # viewpoint is its own axis (perspective, entry 82)
    r"front[- ]facing", r"top[- ]down", r"side[- ]view", r"side[- ]on",
    r"three[- ]quarters?(?: view)?", r"profile view", r"[23]d", r"perspective",
    # colour (§ 14ed)
    r"(?:light|dark|pale|bright|deep)?[- ]?(?:red|orange|yellow|green|blue|purple"
    r"|violet|pink|brown|black|white|gr[ae]y|cyan|magenta|teal|beige|maroon|navy"
    r"|turquoise|lavender|crimson|scarlet|golden|silvery)(?:ish)?",
    r"multi[- ]?colou?red", r"colou?r(?:s|ed|ful|ing)?", r"monochrom(?:e|atic)",
    r"pastel", r"shades?", r"hues?", r"palette", r"tones?", r"toned",
]
RX = re.compile(r"\b(?:" + "|".join(STOP) + r")\b", re.I)
# "against a black background" survives word stripping as "against a background"
BG = re.compile(r"\b(?:against|on|with|over|set against)\s+(?:an?|the)?\s*"
                r"(?:\w+\s+){0,3}?background\b", re.I)
OPENER = re.compile(r"^\s*(?:the|this)\s+\w*\s*(?:is|shows|depicts|features)\b", re.I)
# what stripping leaves stranded: "rendered in shades of blue" -> "rendered in of"
GLUE = {"a", "an", "the", "of", "in", "with", "and", "is", "are", "its", "on", "at",
        "to", "by", "for", "from", "limited", "subtle", "design", "stands", "out", "dominated",
        "made", "up", "composed", "arranged", "small", "squares", "square", "shaped"}


def strip(text):
    """The caption's first sentence with its non-content words removed."""
    t = re.split(r"(?<=[.!?])\s|\n", text.strip(), maxsplit=1)[0]
    t = OPENER.sub(" ", t)
    t = BG.sub(" ", t)
    t = RX.sub(" ", t)
    out = []
    for clause in re.split(r"[,;.]", t):
        w = re.findall(r"[\w'-]+", clause)
        while w and w[0].lower() in GLUE:
            w.pop(0)
        while w and w[-1].lower() in GLUE:
            w.pop()
        if w:
            out.append(" ".join(w))
    return ", ".join(out)


def rows(d, n=None):
    """(ids, stripped merged, {other: stripped text or None}), md5 order."""
    joins = "".join(
        f" LEFT JOIN captions o{k} ON o{k}.image_id = m.image_id AND o{k}.model = '{m}'"
        for k, m in enumerate(OTHERS))
    q = ("SELECT m.image_id, m.text" + "".join(f", o{k}.text" for k in range(len(OTHERS)))
         + " FROM captions m JOIN images i ON i.id = m.image_id" + joins
         + " WHERE m.model='merged' AND i.state='live' AND i.clean_path IS NOT NULL"
         " ORDER BY md5(m.image_id::text)" + (f" LIMIT {int(n)}" if n else ""))
    ids, txt, oth = [], [], {m: [] for m in OTHERS}
    for r in d.execute(q):
        s = strip(r[1])
        if not s:  # nothing left to predict
            continue
        ids.append(r[0])
        txt.append(s)
        for k, m in enumerate(OTHERS):
            o = strip(r[2 + k]) if r[2 + k] else ""
            oth[m].append(o or None)
    return ids, txt, oth


def encode(name, strings):
    """fp16 text vectors, cached per column - the tower is the expensive half."""
    h = hashlib.md5("\n".join(strings).encode()).hexdigest()[:10]
    key = f"{CACHE}-{name}-{h}.npy"
    if os.path.exists(key):
        return np.load(key)
    t0 = time.time()
    out = []
    for s in range(0, len(strings), 65536):  # a phase that prints nothing...
        out.append(embed.query_text(strings[s:s + 65536]).astype(np.float16))
        print(f"    {name}: {s + len(out[-1]):,}/{len(strings):,}"
              f" ({time.time() - t0:.0f}s)", flush=True)
    y = np.vstack(out)
    os.makedirs(os.path.dirname(key) or ".", exist_ok=True)
    np.save(key, y)
    return y


def agreement(Y, oth):
    """Mean text-tower cos of each merged caption with the others present, >= 0."""
    num, cnt = np.zeros(len(Y), np.float32), np.zeros(len(Y), np.float32)
    for m, col in oth.items():
        have = np.array([s is not None for s in col])
        if not have.any():
            continue
        Z = encode(m, [s for s in col if s is not None]).astype(np.float32)
        num[have] += np.einsum("ij,ij->i", Y[have], Z)
        cnt[have] += 1
        print(f"    {m}: present on {have.mean():.3f}, mean cos"
              f" {np.einsum('ij,ij->i', Y[have], Z).mean():.3f}", flush=True)
    w = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    w[np.isnan(w)] = np.nanmedian(w)  # no witness: neither vouched for nor against
    return np.clip(w, 0, None)


def ridge(X, Y, lam, w=None):
    """Closed form; X is 1152-d so this is a 1152x1152 solve, not a training run."""
    Xw = X if w is None else X * w[:, None]
    G = Xw.T @ X
    G[np.diag_indices_from(G)] += lam * np.trace(G) / len(G)
    return np.linalg.solve(G, Xw.T @ Y).T


def cos(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return np.einsum("ij,ij->i", A, B)


def load_vectors(d, ids, chunk=100_000):
    X = np.zeros((len(ids), 1152), np.float32)
    ok = np.zeros(len(ids), bool)
    pos = {i: j for j, i in enumerate(ids)}
    for s in range(0, len(ids), chunk):
        for i, v in suspects.vectors(d, ids[s:s + chunk]).items():
            X[pos[i]] = v
            ok[pos[i]] = True
        print(f"    vectors {min(s + chunk, len(ids)):,}/{len(ids):,}", flush=True)
    return X, ok


def subtractive(X, Bcm, r):
    """The subtraction's content at rank r: top PCs of what colour+medium leave."""
    R = ca.drop(X, Bcm)
    R -= R.mean(0)
    return np.linalg.svd(R[:100_000], full_matrices=False)[2][:r]


def main(n=None):
    d = dbmod.connect()
    t0 = time.time()
    ids, txt, oth = rows(d, n)
    print(f"  {len(ids):,} merged captions with a subject left ({time.time() - t0:.0f}s)")
    for k in range(3):
        print(f"    e.g. {txt[k]!r}  <- title {oth['dataset'][k]!r}")
    X, ok = load_vectors(d, ids)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    Y = encode("merged", txt).astype(np.float32)
    w = agreement(Y, oth)
    print(f"  agreement weight: p10 {np.percentile(w, 10):.3f}  p50 {np.median(w):.3f}"
          f"  p90 {np.percentile(w, 90):.3f}")
    X, Y, w = X[ok], Y[ok], w[ok]
    ids = [i for i, o in zip(ids, ok) if o]
    print(f"  {len(ids):,} with a stored vector")

    ne = min(EVAL_N, len(ids) // 4)  # the tail of the md5 order is held out
    Xf, Yf, wf, Xe, Ye = X[:-ne], Y[:-ne], w[:-ne], X[-ne:], Y[-ne:]
    print(f"\n  held-out cos(prediction, caption vector) on {ne:,} images")
    print(f"    stored vector as-is             {cos(Xe, Ye).mean():.4f}")
    best = {}
    for arm, ww in (("unweighted", None), ("agreement", wf)):
        for m in [s for s in SIZES if s < len(Xf)] + [len(Xf)]:
            line = []
            for lam in LAMBDAS:
                c = cos(Xe @ ridge(Xf[:m], Yf[:m], lam,
                                   None if ww is None else ww[:m]).T, Ye).mean()
                line.append(f"{c:.4f}")
                if m == len(Xf) and c > best.get(arm, (0, -1))[1]:
                    best[arm] = (lam, c)
            print(f"    {arm:<10} n={m:>7,}  " + "  ".join(
                f"l={lam:g}:{s}" for lam, s in zip(LAMBDAS, line)), flush=True)
    rng = np.random.default_rng(0)
    Ws = ridge(Xf, Yf[rng.permutation(len(Yf))], best["unweighted"][0])
    print(f"    shuffled targets                {cos(Xe @ Ws.T, Ye).mean():.4f}   (the floor)")

    fit_p, _ = ca.families(d, 20_000)
    B = ca.colour_axes(*ca.load(d, fit_p))[:64]
    _, M = ma.axes(json.loads((medium.MODELS / "v2.json").read_text()))
    Bcm = np.linalg.qr(np.vstack([B, M]).T)[0].T
    S = subtractive(Xf, Bcm, max(RANKS))
    np.save(f"{CACHE}-basis-subtractive.npy", S)
    for arm, (lam, _) in best.items():
        W = ridge(Xf, Yf, lam, None if arm == "unweighted" else wf)
        _, s, Vt = np.linalg.svd(W, full_matrices=False)
        print(f"\n  {arm} (lambda={lam}): top-64 hold "
              f"{(s[:64]**2).sum() / (s**2).sum():.3f} of W's energy")
        # W's own singular vectors rank directions by coefficient size, and at a
        # small lambda the largest coefficients sit on the *least* varying image
        # directions - the first run put its axes below chance inside the
        # subtraction's high-variance span (0.059 against 0.222 at r=256). The
        # reduced-rank reading ranks by predicted caption variance instead: the
        # top text directions of X W^T, pulled back through W^T.
        U = np.linalg.svd(Xf[::4] @ W.T, full_matrices=False)[2]
        rrr = np.linalg.qr(W.T @ U[:max(RANKS)].T)[0].T
        # that pull-back still carries (X^T X)^-1 and landed further out (0.027).
        # The loadings - the image directions that co-vary with the predicted
        # caption, cov(X) W^T U - are weighted by the variance images really have.
        load = np.linalg.qr(Xf[::4].T @ (Xf[::4] @ (W.T @ U[:max(RANKS)].T)))[0].T
        for name, basis in ((arm, Vt), (f"{arm}-rrr", rrr), (f"{arm}-load", load)):
            for r in RANKS:
                R = basis[:r]
                e_col = ((R @ B.T) ** 2).sum() / r
                e_med = ((R @ M.T) ** 2).sum() / r
                # agreement with subtraction: the fraction of the fitted axes that
                # the subtraction's own top-r directions contain; r/1152 is chance
                e_sub = ((R @ S[:r].T) ** 2).sum() / r
                ang = np.degrees(np.arccos(np.clip(np.linalg.svd(
                    R @ S[:r].T, compute_uv=False), 0, 1)))
                print(f"    {name:<15} top-{r:3d}: {e_col:.3f} of energy in colour-64,"
                      f" {e_med:.3f} in medium (chance {64 / 1152:.3f}, {len(M) / 1152:.4f});"
                      f" {e_sub:.3f} inside subtractive top-{r} (chance {r / 1152:.3f}),"
                      f" angles median {np.median(ang):.0f} deg")
            np.save(f"{CACHE}-basis-{name}.npy", basis[:max(RANKS)])
    print(f"\n  wrote {CACHE}-basis-{{unweighted,agreement}}{{,-rrr,-load}}.npy and -subtractive")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)

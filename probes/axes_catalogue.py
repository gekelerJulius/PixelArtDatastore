"""TODO 82: the axis catalogue - named directions of `emb_image`, one recipe each.

§ 14ec (medium, a fitted head) and § 14ed (colour, an exact-pair residual) named
two flats of the 1152 dimensions. This names the rest we have a handle on
without asking anyone, and checks the catalogue against itself:

* **detector heads** - `image_stats.dither` and `.aa` as free corpus-wide
  labels, fitted on their confident tails. § 14u's trap is a head that only
  re-learns the detector's threshold, so each head is read twice (owner,
  2026-09-28): against the human answers already given (`dither`; `edges` for
  aa), and by rank agreement with the detector inside the band it abstains on.
* **exact pairs** - a transformed copy that provably changes one thing, in
  memory for one forward pass: a horizontal flip (chirality) and the sprite
  flattened onto black, white and grey (background; residuals pooled over the
  three and the stored RGB-under-alpha, owner). Pixel scale is only *checked*:
  `caption.prepare` enlarges by ceil(MIN_PX/side) NEAREST, so a 2x copy of a
  small sprite reaches the encoder as the same image.
* **a facet head** - `perspective` through `image_facets`, 7 values. `style` is
  left out: its values name the medium ("pixel art sprite"), and the hand is
  entry 103's.
* **principal angles** between every subspace, colour-64 and medium-6 included.

A head's axis is found by iterated nullspace projection (INLP): refit on the
projected vectors, remove the new coefficient directions, repeat until a
held-out refit is at chance. Removing the one head's own direction kills that
head by construction (§ 14ec's "0.079, below chance" was partly this) - a refit
is what asks whether the *information* left. A random orthonormal removal at
matched rank is the control. A pair axis is the top singular vectors of the
within-pair residual, and its own read is how much of the held-out pair gap
(1 - cos) removing it closes.

    ./gpu-job.sh axes-embed env PYTHONPATH=$PWD .venv/bin/python probes/axes_catalogue.py embed
    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=$PWD \\
        .venv/bin/python probes/axes_catalogue.py fit
"""
import hashlib
import json
import sys
import time

import numpy as np

from pad import db as dbmod

OUT = dbmod.STORE / "axes"
N = 20_000
SCALE_N = 2_000
BGS = {"black": (0, 0, 0), "white": (255, 255, 255), "grey": (128, 128, 128)}


def half(key):
    """0 = fit, 1 = eval: md5 of the variant family (or the image), so a
    recolour family never straddles the split. The *last* byte: every sample
    here is `ORDER BY md5(id::text) LIMIT n`, so the first byte of an id's md5
    is ~0 across the whole sample and split 19,503 / 497."""
    return hashlib.md5(str(key).encode()).digest()[-1] & 1


def families(d):
    return dict(d.execute(
        "SELECT m.image_id, m.group_id FROM membership m JOIN groups g"
        " ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"))


# ------------------------------------------------------------------ embed (GPU)

def _sample(d, where, n):
    return d.execute(
        "SELECT i.id, coalesce(i.clean_path, i.path) p FROM images i"
        f" WHERE i.state = 'live' AND i.clean_path IS NOT NULL AND {where}"
        " ORDER BY md5(i.id::text) LIMIT ?", (n,)).fetchall()


def _native(p):
    """The file as `caption.prepare` reads it, before its RGB and its enlarge -
    alpha kept, and a palette's transparency index turned into alpha."""
    from PIL import Image
    from pad.caption import MAX_PX
    im = Image.open(p)
    im.thumbnail((MAX_PX, MAX_PX), Image.NEAREST)
    return im.convert("RGBA")


def _enlarge(im):
    """`caption.prepare`'s own integer NEAREST step, on an image already RGB."""
    from PIL import Image
    from pad.caption import MIN_PX
    k = max(1, -(-MIN_PX // max(im.size)))
    return im.resize((im.width * k, im.height * k), Image.NEAREST) if k > 1 else im


def _copies(mode, p):
    """The encoder inputs for one image: [stored-equivalent, transformed...]."""
    from PIL import Image, ImageOps
    try:
        im = _native(p)
    except Exception:
        return None
    # `convert("RGB")` on the RGBA keeps the RGB under alpha=0, exactly as the
    # stored vector saw it (prepare converts the file straight to RGB; for a P
    # image the palette colour of the transparent index is the same thing).
    base = im.convert("RGB")
    if mode == "flip":
        out = [base, ImageOps.mirror(base)]
    elif mode == "bg":
        out = [base] + [Image.alpha_composite(Image.new("RGBA", im.size, c + (255,)),
                                              im).convert("RGB") for c in BGS.values()]
    else:  # scale: the native grid at 2x and 3x, NEAREST
        out = [base] + [base.resize((base.width * k, base.height * k), Image.NEAREST)
                        for k in (2, 3)]
    return [_enlarge(x) for x in out]


def embed(mode, rows, batch=16):
    """(ids, V[n, copies, 1152]) - every copy through the stored model's own
    processor and forward, re-embedding the original too so a pair differs
    only by the transform and not by halfvec storage."""
    import torch
    from pad import embed as E
    from pad.util import tmap
    model, proc = E._load("siglip2")

    def prep(chunk):
        got = [(i, c) for i, c in ((i, _copies(mode, p)) for i, p in chunk) if c]
        if not got:
            return [], None
        flat = [x for _, c in got for x in c]
        return [i for i, _ in got], proc(images=flat, return_tensors="pt")

    ids, out, t0 = [], [], time.time()
    chunks = (rows[k:k + batch] for k in range(0, len(rows), batch))
    with torch.inference_mode():
        for b, (got, px) in enumerate(tmap(prep, chunks, 8, ahead=1)):
            if px is None:
                continue
            v = E._norm(model.get_image_features(**px.to(E.DEVICE, model.dtype)))
            ids += got
            out.append(v.reshape(len(got), -1, v.shape[-1]))
            if b % 100 == 0:
                print(f"  {mode}: {len(ids):,}/{len(rows):,}"
                      f" {len(ids) / (time.time() - t0):.1f} img/s", flush=True)
    return np.array(ids), np.concatenate(out).astype(np.float16)


def cmd_embed():
    OUT.mkdir(exist_ok=True)
    d = dbmod.connect()
    sets = {
        "flip": _sample(d, "true", N),
        # a copy flattened onto a colour only differs where there is alpha
        "bg": _sample(d, "i.has_alpha AND i.alpha_ratio > 0.05", N),
        "scale": _sample(d, "true", SCALE_N),
    }
    for mode, rows in sets.items():
        f = OUT / f"pairs-{mode}.npz"
        if f.exists():  # the expensive half checkpoints per set
            print(f"  {mode}: cached")
            continue
        t0 = time.time()
        ids, V = embed(mode, [(r["id"], r["p"]) for r in rows])
        np.savez(f, ids=ids, V=V)
        print(f"  {mode}: {len(ids):,} images x {V.shape[1]} copies in"
              f" {time.time() - t0:.0f}s", flush=True)


# -------------------------------------------------------------------- fit (CPU)

def unit(X):
    X = np.asarray(X, np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def boot(fn, *arrays, n=200, seed=0):
    """(point, lo, hi) of fn over items, resampled together."""
    rng = np.random.default_rng(seed)
    m = len(arrays[0])
    got = [fn(*(a[ix] for a in arrays)) for ix in rng.integers(0, m, (n, m))]
    return fn(*arrays), np.percentile(got, 2.5), np.percentile(got, 97.5)


def orth(B, W):
    """B with W's directions appended, orthonormal, minus what B already spans."""
    W = W - (W @ B.T) @ B if len(B) else W
    q, r = np.linalg.qr(W.T)
    q = q[:, np.abs(np.diag(r)) > 1e-6 * np.abs(r).max()]
    return np.vstack([B, q.T]).astype(np.float32)


def random_basis(r, seed=0):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.standard_normal((1152, r)))[0].T.astype(np.float32)


def _score(y, s, k):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    if k == 2:
        return boot(roc_auc_score, y, s)
    return boot(balanced_accuracy_score, y, s)


def _fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X, y)


def _predict(clf, X, k):
    return clf.decision_function(X) if k == 2 else clf.predict(X)


def inlp(Xf, yf, Xe, ye, cap):
    """Iterated nullspace projection until a held-out refit is at chance.

    Returns (basis, first head, C, curve). C is chosen once, on the stored
    vectors by inner CV, and held: a C re-tuned per round could stop early on
    an underfit and call it chance.
    """
    from sklearn.linear_model import LogisticRegressionCV
    k = len(set(yf))
    chance = 0.5 if k == 2 else 1 / k
    C = float(np.atleast_1d(LogisticRegressionCV(
        Cs=[0.1, 1, 10, 100], cv=3, class_weight="balanced", max_iter=3000,
        scoring="roc_auc" if k == 2 else "balanced_accuracy").fit(Xf, yf).C_)[0])
    B, curve, head = np.zeros((0, Xf.shape[1]), np.float32), [], None
    while True:
        clf = _fit(drop(Xf, B), yf, C)
        head = clf if head is None else head
        s = _score(ye, _predict(clf, drop(Xe, B), k), k)
        curve.append((len(B),) + s)
        print(f"    rank {len(B):3d}  held-out {s[0]:.4f} [{s[1]:.4f},{s[2]:.4f}]"
              f"  (chance {chance:.3f})", flush=True)
        if s[1] <= chance or len(B) >= cap:
            return B, head, C, curve
        W = clf.coef_
        B = orth(B, W - W.mean(0) if k > 2 else W)


def control(Xf, yf, Xe, ye, r, C):
    """A random removal at matched rank must leave a refit head standing."""
    k = len(set(yf))
    Q = random_basis(r)
    return _score(ye, _predict(_fit(drop(Xf, Q), yf, C), drop(Xe, Q), k), k)


def drop(V, B):
    if not len(B):
        return V
    out = V - (V @ B.T) @ B
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _stats_rows(d, where, n):
    return [r[0] for r in d.execute(
        "SELECT s.image_id FROM image_stats s JOIN images i ON i.id = s.image_id"
        f" WHERE i.state = 'live' AND i.clean_path IS NOT NULL AND {where}"
        " ORDER BY md5(s.image_id::text) LIMIT ?", (n,))]


def _vectors(d, ids):
    from pad import suspects
    vec = suspects.vectors(d, ids)
    ids = [i for i in ids if i in vec]
    return ids, unit([vec[i] for i in ids])


def detector(d, fam, col, neg, pos, mid, human):
    """A head on the detector's confident tails; read on the humans and the band."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    print(f"\n  {col}: tails {neg} vs {pos}; band {mid}", flush=True)
    ids = (_stats_rows(d, neg, N // 2), _stats_rows(d, pos, N // 2))
    y = {i: 0 for i in ids[0]} | {i: 1 for i in ids[1]}
    ids, X = _vectors(d, list(y))
    y = np.array([y[i] for i in ids])
    h = np.array([half(fam.get(i, i)) for i in ids])
    B, head, C, curve = inlp(X[h == 0], y[h == 0], X[h == 1], y[h == 1], 64)
    ctl = control(X[h == 0], y[h == 0], X[h == 1], y[h == 1], max(len(B), 1), C)
    print(f"    random rank {max(len(B), 1)}: held-out {ctl[0]:.4f} [{ctl[1]:.4f},{ctl[2]:.4f}]")
    reads = {}

    # 1. the humans who already answered, beside the detector on the same rows
    ans = dict(d.execute(
        "SELECT f.image_id, f.value FROM image_facts f WHERE f.attr = ?"
        " AND f.source = 'human' AND f.value <> 'unclear'", (human[0],)).fetchall())
    hid, H = _vectors(d, list(ans))
    yh = np.array([int(ans[i] in human[1]) for i in hid])
    det = dict(d.execute(f"SELECT image_id, {col} FROM image_stats"
                         " WHERE image_id = ANY(?)", (hid,)).fetchall())
    ok = np.array([det.get(i) is not None and det[i] >= 0 for i in hid])
    hs = head.decision_function(H)[ok]
    ds = np.array([det[i] for i, o in zip(hid, ok) if o], np.float32)
    yh = yh[ok]
    reads["human"] = {"n": int(ok.sum()), "positives": int(yh.sum()),
                      "head": boot(roc_auc_score, yh, hs),
                      "detector": boot(roc_auc_score, yh, ds)}
    print(f"    humans ({human[0]}, {ok.sum()} answers, {yh.sum()} positive):"
          " head AUC {:.4f} [{:.4f},{:.4f}]".format(*reads["human"]["head"])
          + "  detector AUC {:.4f} [{:.4f},{:.4f}]".format(*reads["human"]["detector"]))

    # 2. the band the tails left out - rank agreement with the detector there
    mids = _stats_rows(d, mid, 5_000)
    mids, M = _vectors(d, mids)
    det = dict(d.execute(f"SELECT image_id, {col} FROM image_stats"
                         " WHERE image_id = ANY(?)", (mids,)).fetchall())
    ds = np.array([det[i] for i in mids], np.float32)
    rho = lambda a, b: spearmanr(a, b).statistic
    reads["band"] = {"n": len(mids), "spearman": boot(rho, head.decision_function(M), ds)}
    print("    band ({} rows): Spearman(head, {}) {:.4f} [{:.4f},{:.4f}]".format(
        len(mids), col, *reads["band"]["spearman"]))
    return B, {"method": "inlp", "C": C, "curve": curve, "control": ctl, **reads}


def perspective(d, fam):
    print("\n  perspective (image_facets, 7 values)", flush=True)
    lab = dict(d.execute("SELECT image_id, perspective FROM image_facets"
                         " WHERE perspective IS NOT NULL").fetchall())
    ids, X = _vectors(d, list(lab))
    y = np.array([lab[i] for i in ids])
    vals, cnt = np.unique(y, return_counts=True)
    print("    " + ", ".join(f"{v} {c}" for v, c in zip(vals, cnt)))
    h = np.array([half(fam.get(i, i)) for i in ids])
    # a value one half lacks cannot be scored and moves chance under the curve
    both = [v for v in vals if min((y[h == 0] == v).sum(), (y[h == 1] == v).sum()) >= 5]
    ok = np.isin(y, both)
    X, y, h = X[ok], y[ok], h[ok]
    B, _, C, curve = inlp(X[h == 0], y[h == 0], X[h == 1], y[h == 1], 96)
    ctl = control(X[h == 0], y[h == 0], X[h == 1], y[h == 1], max(len(B), 1), C)
    print(f"    random rank {max(len(B), 1)}: held-out {ctl[0]:.4f} [{ctl[1]:.4f},{ctl[2]:.4f}]")
    return B, {"method": "inlp", "C": C, "curve": curve, "control": ctl,
               "counts": dict(zip(vals.tolist(), cnt.tolist()))}


PAIR_RANKS = (1, 2, 4, 8, 16, 32, 64)


def pair_axis(fam, mode):
    """Top singular vectors of the within-copy-set residual, fitted on one half
    and read on the other as the share of each held-out pair *difference*'s
    energy that lies inside them (a random subspace holds r/1152).

    Not the closure of the pair gap 1 - cos after removing the axes, which was
    the first read: it went *negative* (-0.30 at 64 axes, flip) because the
    top residual directions also carry much of the energy the pair shares, and
    removing that and renormalising makes what difference is left look larger.
    """
    z = np.load(OUT / f"pairs-{mode}.npz")
    ids, V = z["ids"], z["V"].astype(np.float32)
    V /= np.linalg.norm(V, axis=2, keepdims=True)
    h = np.array([half(fam.get(int(i), int(i))) for i in ids])
    R = (V - V.mean(1, keepdims=True))[h == 0].reshape(-1, V.shape[2])
    _, s, Vt = np.linalg.svd(R, full_matrices=False)
    B = Vt[:max(PAIR_RANKS)].astype(np.float32)
    D = (V[h == 1, 1:] - V[h == 1, :1]).reshape(-1, V.shape[2])
    # a symmetric sprite's flip (an opaque sprite's flattening) is the same
    # image: no difference to place, and it would divide by zero
    moved = (D ** 2).sum(1) > 1e-6
    print(f"  {mode}: {1 - moved.mean():.3f} of held-out copies are the original", flush=True)
    D = D[moved]
    gap = 1 - (V[h == 1, :1] * V[h == 1, 1:]).sum(2)
    print(f"\n  {mode}: fit {int((h == 0).sum()):,} / eval {int((h == 1).sum()):,} images,"
          f" {V.shape[1]} copies; held-out 1-cos {gap.mean():.4f} (p95"
          f" {np.percentile(gap, 95):.4f}); residual energy in top-64"
          f" {(s[:64] ** 2).sum() / (s ** 2).sum():.3f}", flush=True)
    inside = lambda Bx: ((D @ Bx.T) ** 2).sum(1) / (D ** 2).sum(1)
    curve, Q = [], random_basis(max(PAIR_RANKS))
    for r in PAIR_RANKS:
        e, q = boot(np.mean, inside(B[:r])), boot(np.mean, inside(Q[:r]))
        curve.append((r,) + e + q)
        print(f"    {r:2d} axes hold {e[0]:.3f} [{e[1]:.3f},{e[2]:.3f}] of the held-out"
              f" difference   random {q[0]:.3f}", flush=True)
    half_r = next((r for r, e, *_ in curve if e >= 0.5), max(PAIR_RANKS))
    return B, {"method": "pair-residual", "gap": float(gap.mean()), "curve": curve,
               "rank": half_r}


def scale_check():
    """Pixel scale is verified, not fitted (owner): cos(original, kx copy)."""
    z = np.load(OUT / "pairs-scale.npz")
    V = z["V"].astype(np.float32)
    V /= np.linalg.norm(V, axis=2, keepdims=True)
    out = {}
    print(f"\n  scale: {len(V):,} images")
    for j, k in ((1, 2), (2, 3)):
        c = (V[:, 0] * V[:, j]).sum(1)
        out[f"{k}x"] = {"mean": float(c.mean()), "p5": float(np.percentile(c, 5)),
                        "min": float(c.min()), "share_ge_0.999": float((c >= 0.999).mean())}
        print(f"    {k}x: cos mean {c.mean():.5f}  p5 {np.percentile(c, 5):.5f}"
              f"  min {c.min():.5f}  share >= 0.999 {(c >= 0.999).mean():.3f}")
    return out


class Reads:
    """What an axis should *not* take with it: recolour retrieval on § 14ed's
    eval families, KnownWorld class retrieval, and § 14ec's folded kind head."""

    def __init__(self, d):
        from pad import bench, medium
        from probes.colour_axes import families as cfam, load
        self.retr = bench.retrieval_hits
        _, ev = cfam(d, N)
        self.Ve, self.fe = load(d, ev)
        ids, _, _, lab, _ = bench.evalset(d, 1000, source="gt:knownworld")
        from pad import suspects
        vec = suspects.vectors(d, ids)
        j = [k for k, i in enumerate(ids) if i in vec]
        self.K, self.kl = unit([vec[ids[k]] for k in j]), lab[j]
        m = json.loads((medium.MODELS / "v2.json").read_text())
        T = np.array(m["text"], np.float32)
        coef, sc = np.array(m["coef"], np.float32), np.array(m["scale"], np.float32)
        P = len(m["prompts"])
        self.W = coef[:, :P] / sc[:P] @ T + coef[:, P:] / sc[P:]
        self.const = np.array(m["b"], np.float32) - (
            coef * (np.array(m["mean"], np.float32) / sc)).sum(1)
        hl = {i: k for i, k in d.execute(
            "SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"
            " AND human_medium NOT IN ('unclear', 'pixel art')")}
        vec = suspects.vectors(d, list(hl))
        hid = [i for i in hl if i in vec and hl[i] in m["kinds"]]
        self.H, self.y = unit([vec[i] for i in hid]), np.array([m["kinds"].index(hl[i]) for i in hid])
        self.base = self.items(np.zeros((0, 1152), np.float32))

    def items(self, B):
        return {"recolour": self.retr(drop(self.Ve, B), self.fe)[0],
                "knownworld": self.retr(drop(self.K, B), self.kl)[0],
                "kind": ((drop(self.H, B) @ self.W.T + self.const).argmax(1)
                         == self.y).astype(float)}

    def __call__(self, name, B):
        from probes.colour_axes import paired
        got, ctl, out = self.items(B), self.items(random_basis(len(B), 1)), {}
        line = f"    {name:<12} r={len(B):3d}"
        for k, b in self.base.items():
            a, q = paired(b, got[k]), paired(b, ctl[k])
            out[k] = {"axis": a, "random": q}
            line += f"  {k} {a[0]:+.4f} [{a[1]:+.4f},{a[2]:+.4f}] (rnd {q[0]:+.4f})"
        print(line, flush=True)
        return out


def angles(bases):
    """Median principal angle and the energy share of A inside B, against the
    r_B/1152 a random subspace would hold."""
    from scipy.linalg import subspace_angles
    names, out = list(bases), {}
    print("\n  principal angles: median degrees / share of row inside column (chance)")
    print("    " + " " * 12 + "".join(f"{n:>22}" for n in names))
    for a in names:
        line = f"    {a:<12}"
        for b in names:
            A, Bb = bases[a], bases[b]
            med = float(np.degrees(np.median(subspace_angles(A.T, Bb.T))))
            share = float(((A @ Bb.T) ** 2).sum() / len(A))
            out[f"{a}|{b}"] = {"median_deg": med, "share": share,
                               "chance": len(Bb) / A.shape[1]}
            line += f"{med:8.1f}° {share:.3f} ({len(Bb) / A.shape[1]:.3f})"
        print(line, flush=True)
    return out


def cmd_fit():
    from pad import medium
    from probes import colour_axes, medium_axes
    d = dbmod.connect()
    fam = families(d)
    bases, meta = {}, {}

    fit_p, _ = colour_axes.families(d, N)
    bases["colour"] = colour_axes.colour_axes(*colour_axes.load(d, fit_p))[:64]
    meta["colour"] = {"method": "pair-residual (§ 14ed)", "rank": 64}
    _, bases["medium"] = medium_axes.axes(json.loads((medium.MODELS / "v2.json").read_text()))
    meta["medium"] = {"method": "folded kind head (§ 14ec)", "rank": len(bases["medium"])}

    # `dither` > 0.05 is the certified positive (§ 14at); `aa` <= 0.0033 is the
    # hard-pixels certifier (0.957) and its positive tail is the top decile
    bases["dither"], meta["dither"] = detector(
        d, fam, "dither", "dither = 0", "dither > 0.05", "dither > 0 AND dither <= 0.05",
        ("dither", {"dithered"}))
    bases["aa"], meta["aa"] = detector(
        d, fam, "aa", "aa >= 0 AND aa <= 0.0033", "aa >= 0.0385", "aa > 0.0033 AND aa < 0.0385",
        ("edges", {"anti-aliased", "soft shading only"}))
    bases["perspective"], meta["perspective"] = perspective(d, fam)
    for mode in ("flip", "bg"):
        bases[mode], meta[mode] = pair_axis(fam, mode)
    meta["scale"] = scale_check()

    print("\n  what each axis takes with it: paired delta against stored vectors,"
          " random orthonormal at matched rank in brackets", flush=True)
    reads = Reads(d)
    print("    stored: " + "  ".join(f"{k} {v.mean():.4f}" for k, v in reads.base.items()))
    at = {k: B[:meta[k].get("rank", len(B))] for k, B in bases.items()}
    for k, B in at.items():
        meta[k]["reads"] = reads(k, B)
        # the yardstick's survival half, as an equivalence bound: at n=20k the
        # recolour read resolves 0.001, so "CI touches zero" failed medium on
        # -0.0005. -0.01 is a nineteenth of what colour's own removal buys on
        # it (+0.19). KnownWorld is 105 items and blind inside +-0.05, so it
        # is reported and not gated on
        meta[k]["survives"] = meta[k]["reads"]["recolour"]["axis"][1] >= -0.01
    meta["angles"] = angles({k: B for k, B in at.items() if len(B)}
                            | {"colour16": bases["colour"][:16]})

    np.savez(OUT / "v1.npz", **bases)
    (OUT / "v1.json").write_text(json.dumps(
        {"made": dbmod.utcnow().isoformat(), "rows": "each array is an orthonormal"
         " basis, rows best-first; `rank` is where the axis's own read is done",
         **meta}, indent=1, default=float))
    print(f"\n  wrote {OUT / 'v1.npz'} and v1.json")


if __name__ == "__main__":
    {"embed": cmd_embed, "fit": cmd_fit}[sys.argv[1]]()

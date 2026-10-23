"""What medium an image is: pixel art, or which kind of not-pixel-art.

`notpix` ranks by one fixed formula over its prompt list - max cosine to a
not-pixel phrase minus max cosine to a pixel-art one. This learns the weighting
instead, over PROMPTS' cosines plus the vector, and names the kind:
the conditioning tag generation.md's anneal wants from its first run, which
nothing wrote reliably - attrs' own `medium` called 28 of 38 hand-labelled
pixel art "digital painting".

Two heads, because the two questions have labels of very different sizes:

* P(pixel art): LightGBM with suspects' tuned parameters, on every answer that
  says either way - the suspects decks' keeps, their `p` answers, and each
  `human_medium` / `is_pixel_art`. With a whole source held out, against the
  zero-shot score: r/PixelArt 0.828 -> 0.948, r/IndieDev 0.704 -> 0.890,
  r/gamedevscreens 0.711 -> 0.881 (docs/measured/embedder.md § 4f).
* which of `attrs.MEDIA` it is when it is not: a multinomial logistic on
  `human_medium` alone. 0.877 balanced accuracy on the five kinds that had 30+
  labels, against 0.53 for the nearest MEDIA name zero-shot (§ 4f).

§ 4e's case against a learned head was that three scraped subreddits teach
three kinds of negative. The features are still the prompt list's cosines, the
negatives now come from every source a person labelled, and held-out-source is
the test that argument asked for - passed here rather than assumed.

Beside `stats.notpix`, not over it: the attrs deck's gate, the notpix queue,
dither, align and generation.md all read that column on its own scale.

Two `image_facts` rows per image: `medium:pixel` (value = the round, conf =
P(pixel art)) and `medium:kind` (value = the likeliest of MEDIA, pixel art
included; conf = its probability). The deck is `medium:card`, answered at
/label?q=medium into `images.human_medium` - the column `labels` reads, so an
answer is the next round's training data with no copy.
"""
import datetime
import json
import re
import time
from collections import Counter

import numpy as np

from . import db as dbmod
from . import dupes, notpix, pg, suspects
from .db import utcnow

PIX, KIND, CARD = "medium:pixel", "medium:kind", "medium:card"
RETIRED = "medium:gate_retired"     # retire_gate's own mark; see there
MODELS = dbmod.STORE / "medium_models"
LOCK = dbmod.STORE / "medium_round.lock"
PIXEL = "pixel art"
# The card is one dimension now, not nine: pixel art, not pixel art, and the
# band between them (owner, 2026-09-21). The gate is a P(pixel art) threshold,
# so a nine-way medium was answering a question nothing downstream asked, and
# splitting the borderline images between "pixel art" and "digital painting"
# put this head's own error band into two classes as noise. `attrs.MEDIA` is
# untouched: the nine-value answers already given stay as they are and still
# train the kind head - `fold` only reads them one-dimensionally.
NOTPIX = "not pixel art"
BORDER = "borderline"
# Clear pixel art, split out of PIXEL (owner, 2026-09-29): most of the second
# gate cohort's "pixel art" were pixelated digital drawings at the edge of the
# medium, and losing those to the gate is fine. So `fold` reads TRUE as PIXEL
# everywhere, and only `gate_loss` tells them apart (TRUE_SINCE).
TRUE = "true pixel art"
TRUE_SINCE = datetime.datetime(2026, 9, 29, 12, 45, tzinfo=datetime.timezone.utc)   # the button shipped
VALUES = [TRUE, PIXEL, NOTPIX, BORDER]
# The answers are one axis of pixel-art-ness (owner, 2026-09-29), and
# everything else - the old kinds, `unclear` - sits at 0 as `fold` reads it.
# Borderline sits at 0 too: it was 1/3 until the split deck showed the owner
# putting PvZ paintings and 3D renders there (§ 14fq), and the owner ruled it
# the same as not pixel art for training - retired, never a positive, the
# value kept only as a tag for later. A "pixel art" given before TRUE_SINCE is scored 2/3 like a
# new one: that card had no stronger answer, and the owner's pixel art then
# included a looser "raster game asset" (the third blind sample,
# docs/measured/bookkeeping.md § 14fp). `pad reask --deal medium --split` asks
# those again so the ones that are true pixel art can move up.
SCORE = {TRUE: 1.0, PIXEL: 2 / 3}
# A 3-5 on the taste card is a medium answer too (owner, 2026-09-29): that card
# has its own "not pixel art" key, so a score on it says the drawing is pixel
# art, and a 4 or 5 says clearly so. A floor under the medium answers, never a
# vote against them. 1 and 2 say nothing about the medium - a 1 is a reject.
# Bulk scores are left out as every trainer leaves them out (`answers.NOT_BULK`).
# `fit` does not train on these (§ 14fq).
PREF = {"3": PIXEL, "4": TRUE, "5": TRUE}


def pref_medium(db):
    """{image_id: TRUE or PIXEL} from the owner's 3-5 taste scores."""
    from . import answers
    return {i: PREF[v] for i, v in db.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = 'pref' AND value = ANY(?)"
        " AND " + answers.NOT_BULK, (list(PREF),))}


def fold(k):
    """A `human_medium` value as the 1-D discriminator reads it.

    Everything that is not pixel art and not the boundary is one class. The old
    `unclear` (115 answers) meant "I cannot tell", never "borderline", so it
    folds in with the rest rather than seeding the new boundary class with a
    different question's answers; `BORDER` is a distinct value for that reason
    and starts empty.
    """
    return PIXEL if k == TRUE else k if k in (PIXEL, BORDER) else NOTPIX
DECKS = ("reject_suspect", "reject_suspect:holdout", "reject_suspect:again")
# `image_facts.source` for everything this module writes. The model is named in
# `value` (the round) where it matters; the source says which instrument.
SOURCE = "probe:siglip2"
# A kind needs this many answers for a column in the kind head. Screenshot had
# 5 and vector/flat 7 on 2026-09-14; the kind strata below are how they grow.
MIN_KIND = 5
KIND_TARGET = 100   # a kind under this gets its own stratum every round
KIND_CARDS = 20     # per starved kind, from where the head rates it likeliest
KIND_POOL = 1_000
PIX_CARDS = 100     # where P(pixel art) is nearest 0.5
MARGIN_CARDS = 60   # not pixel art, and the top two kinds nearly tied
RANDOM_CARDS = 40   # uniform: the only stratum `tally` reads as unbiased
# wider than the cards for suspects.UNCERTAIN_POOL's reason: the literal
# closest rows barely move between rounds and would be dealt again
POOL = 1_400
_LOADED = {}
# notpix's 24 first, in order: `evaluate` reads its zero-shot score off those
# columns. The rest are the glossary's own words plus hard cases it names, so
# the definitions a person labels by are what the head is steered by. 122
# against 24 on 2026-09-14: kind balanced accuracy 0.708 -> 0.721, paired 95%
# [-0.002, +0.034]; P(pixel art) unmoved within [-0.0004, +0.0011] AUC. The
# file scalars (stats, clean, aa, dither, sheet, format) bought neither head
# anything on top, so they stay out (docs/measured/embedder.md § 4g) - and on
# held-out sources too, once a retired row's missing columns stop naming its
# label: pixilart +0.0015 [-0.010, +0.014] (§ 14fa).
EXTRA_PROMPTS = [
    "a pixel art character sprite on a transparent background", "a pixel art icon",
    "a pixel art animation frame", "an isometric pixel art building", "a 16-bit game screenshot",
    "a pixel art portrait", "a 1-bit pixel art drawing", "a dithered pixel art gradient",
    "a pixel art font", "a mockup of a retro video game level",
    "an oil painting", "a watercolour painting", "a fantasy concept art illustration",
    "an AI-generated image in a pixel style", "a blurry upscaled low resolution image",
    "a flat vector illustration", "an emoji", "a mobile game icon", "a cartoon with thick outlines",
    "an ink drawing", "a doodle on lined paper", "a hand-drawn map",
    "a Blender viewport with a wireframe mesh", "a low-poly 3D model", "a voxel model",
    "a plain white clay render", "a photo of a painted miniature", "a photo of a drawing on paper",
    "a screenshot of a Unity editor", "a screenshot of a first-person shooter",
    "a game HUD with health bars", "a screenshot of a tweet", "a node graph editor",
    "a spreadsheet", "a terminal window with text", "a meme with a caption",
]


def prompts():
    from .attrs import MEDIA_MEANS
    means = []
    for k, (one, ex) in MEDIA_MEANS.items():
        if k != "unclear":
            means += [k, one] + [p.strip() for p in re.split(r",|\(|\)", ex) if len(p.strip()) > 3]
    return list(dict.fromkeys(notpix.PIXEL + notpix.NOT_PIXEL + means + EXTRA_PROMPTS))


def labels(db, pref=True):
    """{image_id: (1 pixel art / 0 not, kind or None)} from a person's answers.

    Weakest first, each later source overriding: a suspects keep says pixel
    art only by default - `p` was one keystroke away - a 3-5 taste score says
    it outright but answers another question (`PREF`), and `human_medium`
    names the kind outright. `fold` reads it one-dimensionally, and a
    borderline answer is a not-pixel-art row (owner, 2026-09-29, `SCORE`).
    """
    got = {}
    for i, in db.execute("SELECT image_id FROM verdicts WHERE model = ANY(?)"
                         " GROUP BY image_id HAVING bool_and(ok)", (list(DECKS),)):
        got[i] = (1, None)
    for i, ok in db.execute("SELECT image_id, ok FROM verdicts WHERE model = 'is_pixel_art'"):
        got[i] = (int(ok), None)
    for i, in db.execute("SELECT image_id FROM verdicts WHERE model LIKE '%:notpix'"):
        got[i] = (0, None)
    for i in pref_medium(db) if pref else ():
        got[i] = (1, None)
    # A re-ask on the 1-D card resolves "3d render" to "not pixel art", which
    # agrees with it and drops the kind: the answer log still has the kind.
    kinds = dict(db.execute(
        "SELECT DISTINCT ON (a.image_id) a.image_id, a.value FROM answers a"
        " JOIN images i ON i.id = a.image_id AND i.human_medium = ?"
        " WHERE a.task = 'medium' AND a.value <> ALL(?) ORDER BY a.image_id, a.at DESC, a.id DESC",
        (NOTPIX, [NOTPIX, TRUE, PIXEL, BORDER, "unclear"])).fetchall())
    for i, k in db.execute("SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"):
        k = kinds.get(i, k)
        # the raw nine-value answer stays the kind head's label; only the
        # binary half is folded, so the vocabulary change costs no training row
        got[i] = (int(fold(k) == PIXEL), k)
    return got


def soft_pixel(db):
    """{image_id: weighted share of 'pixel art' among its medium answers} from
    the answer log (entry 100), the newest answer weighing twice the oldest.
    A borderline answer counts against, as `labels` counts it."""
    from . import answers
    out = {}
    for i, sh in answers.soft(db, "medium").items():
        pix = sh.get(PIXEL, 0.0) + sh.get(TRUE, 0.0)
        other = sum(w for k, w in sh.items() if fold(k) != PIXEL)
        if pix + other:
            out[i] = pix / (pix + other)
    return out


def split_ids(db):
    """Images that resolve to a plain "pixel art" answered only before
    TRUE_SINCE, whose file a card can still show: the re-ask that splits them
    into true pixel art and the edge of the medium. Retired ones included - a
    gate-retired image a person now calls true pixel art is restored by it."""
    from . import answers
    return [i for i, path, clean in db.execute(
        "SELECT i.id, i.path, i.clean_path FROM images i WHERE i.human_medium = ?"
        " AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = i.id"
        "   AND a.task = 'medium' AND a.at >= ?) ORDER BY md5(i.id::text)",
        (PIXEL, TRUE_SINCE)) if answers._served(path, clean)]


def soft_rows(X, y, s):
    """(X, y, weight) with each row whose share `s` is strictly between 0 and 1
    split in two - a positive weighted s and a negative weighted 1-s - which is
    how a classifier that takes a sample weight trains on a soft label."""
    mix = (s > 0) & (s < 1)
    return (np.vstack([X, X[mix]]), np.r_[np.where(mix, 1, y), np.zeros(mix.sum(), int)],
            np.r_[np.where(mix, s, 1.0), 1 - s[mix]])


def _x(m, V):
    """The feature matrix: the prompt cosines, then the vector. v1 froze
    notpix's two lists as `pos`/`neg`; later rounds freeze all of PROMPTS."""
    if "text" in m:
        return np.hstack([V @ m["text"].T, V])
    return np.hstack([V @ m["pos"].T, V @ m["neg"].T, V])


def _kind_head():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # balanced: 118 3d renders against 5 screenshots, and a rare kind is the
    # one a style-transfer prefix most needs named
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=3000))


def _pix_head():
    import lightgbm as lgb
    return lgb.LGBMClassifier(**suspects.LGBM)


def fit(db, report=True, soft=False):
    """A frozen round as plain JSON: the booster as LightGBM text, the kind
    head as numbers, and the prompt vectors, so scoring never loads a tower.

    `soft` trains the pixel head on the answer log's weighted share where an
    image was asked more than once (owner, 2026-09-27); the kind head takes
    the resolved answer. Off by default: paired against hard labels it tied,
    +0.0043 [-0.0082, +0.0161] log loss on 208 re-asked rows (§ 14fn,
    `probes/soft_medium.py`)."""
    from . import embed

    # Not the taste card's 3-5s: paired on the medium card's own answers they
    # ranked no better, AUC -0.0010 [-0.0061, +0.0042], and cost +0.0146
    # [+0.0100, +0.0191] log loss by tilting the prior (probes/pref_medium.py,
    # § 14fq). They still keep an image from the gate (`retire_gate`).
    # Borderline trains as the 0 `labels` reads it as. Left out on 2026-09-29,
    # when as a 0 it cost AUC -0.0117 [-0.0224, -0.0009]; with the split deck
    # answered it ties, +0.0011 [-0.0074, +0.0092] - a bound a ninth of the
    # refit's +0.081 over v4 - and wins log loss -0.0188 [-0.0226, -0.0150]
    # on 3,255 answers since v4 (probes/border_medium.py, § 14fq).
    lab = labels(db, pref=False)
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    print(f"  {len(ids):,} answered images with a vector ({len(lab) - len(ids)} without)", flush=True)
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    m = {"prompts": prompts()}
    m["text"] = embed.query_text(m["prompts"])
    X = _x(m, V)
    y = np.array([lab[i][0] for i in ids])
    kind = np.array([lab[i][1] or "" for i in ids])
    # NOTPIX and `unclear` are answers to the 1-D card, not kinds: they became
    # `human_medium` values on 2026-09-21 and MIN_KIND then let them in as two
    # catch-all classes, which cost the kind head 0.674 -> 0.467 balanced
    # accuracy in one round (screenshot 43/140, vector 19/76). BORDER is the
    # same kind of answer and arrived after v4 was frozen: at the next round
    # its 777 rows would have been an eighth class, and `caption` opens with
    # this head's word (probes/kind_strata.py, § 14iv).
    counts = Counter(str(k) for k in kind if k not in ("", TRUE, PIXEL, NOTPIX, BORDER, "unclear"))
    rows = np.isin(kind, [k for k, n in counts.items() if n >= MIN_KIND])
    sp = soft_pixel(db) if soft else {}
    Xs, ys, ws = soft_rows(X, y, np.array([sp.get(i, y[k]) for k, i in enumerate(ids)], float))
    pix = _pix_head().fit(Xs, ys, sample_weight=ws)
    head = _kind_head().fit(X[rows], kind[rows])
    sc, lr = head[0], head[-1]
    m = {"prompts": m["prompts"], "text": m["text"].tolist(),
         "booster": pix.booster_.model_to_string(), "kinds": lr.classes_.tolist(),
         "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
         "coef": lr.coef_.tolist(), "b": lr.intercept_.tolist(),
         "n": len(ids), "not_pixel": int((y == 0).sum()), "counts": dict(counts),
         "at": time.time()}
    if report:
        m["report"] = evaluate(db, ids, X, y, kind, rows)
    return m


def evaluate(db, ids, X, y, kind, rows):
    """Held-out numbers for a fit: family folds, and each big source left out.

    Family folds because a recolour in the test fold of a sprite in the train
    fold is the same answer twice. The source rows are the test § 4e set: the
    pooled AUC is flattered by lpc's 1,500 all-positive cards, and a source the
    head never saw is what the next scrape will be.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    fam = dict(db.execute("SELECT id, shape_sha FROM images WHERE shape_sha <> ''"))
    src = dict(db.execute("SELECT id, source FROM images"))
    g = np.array([fam.get(i) or str(i) for i in ids])
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        oof[te] = _pix_head().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    out = {"auc": float(roc_auc_score(y, oof)), "sources": {}}
    s = np.array([src.get(i, "") for i in ids])
    zs = notpix_of(X)                               # notpix's own score
    for name in sorted(set(s)):
        te = s == name
        if min(y[te].sum(), (1 - y[te]).sum()) < 20 or te.all():
            continue
        p = _pix_head().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        out["sources"][name] = {"n": int(te.sum()), "not_pixel": int((y[te] == 0).sum()),
                                "auc": float(roc_auc_score(y[te], p)),
                                "zero_shot": float(roc_auc_score(y[te], -zs[te]))}
    Xk, k, gk = X[rows], kind[rows], g[rows]
    pred = np.empty(len(k), object)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xk, k, gk):
        pred[te] = _kind_head().fit(Xk[tr], k[tr]).predict(Xk[te])
    out["kind_balanced"] = float(balanced_accuracy_score(k, pred))
    out["kind_recall"] = {c: [int(((k == c) & (pred == c)).sum()), int((k == c).sum())]
                          for c in sorted(set(k))}
    return out


def models():
    return sorted((p.stem for p in MODELS.glob("v*.json")), key=lambda s: int(s[1:]))


def load(name):
    """Round `name` with its arrays rebuilt, parsed once per process."""
    if name not in _LOADED:
        m = json.loads((MODELS / f"{name}.json").read_text())
        for k in ("pos", "neg", "text", "mean", "scale", "coef", "b"):
            if k in m:
                m[k] = np.asarray(m[k], np.float32 if k in ("pos", "neg", "text") else float)
        _LOADED[name] = m
    return _LOADED[name]


# notpix.score_vectors, read off the columns `_x` already built. `prompts()`
# opens with notpix.PIXEL then notpix.NOT_PIXEL in order, and v1's "pos"/"neg"
# arrays *are* those two lists, so the slice is right for every round. This is
# why `notpix` is no longer a stage: it was a second GPU pass over the same
# vectors for a number that falls out of this one (TODO entry 53).
_NP, _NN = len(notpix.PIXEL), len(notpix.NOT_PIXEL)


def notpix_of(X):
    """`stats.notpix`'s own scale, from the first 24 prompt cosines of `_x`."""
    return X[:, _NP:_NP + _NN].max(1) - X[:, :_NP].max(1)


def predict(m, V):
    """(P(pixel art), P(kind | not pixel art) over m['kinds'], notpix score)
    for (n, 1152) vectors."""
    X = _x(m, V)
    p = suspects._booster(m).predict(X)
    z = ((X - m["mean"]) / m["scale"]) @ m["coef"].T + m["b"]
    if z.shape[1] == 1:                 # sklearn's two-class head is one logit
        z = np.hstack([np.zeros_like(z), z])
    q = np.exp(z - z.max(1, keepdims=True))
    return p, q / q.sum(1, keepdims=True), notpix_of(X)


def top(m, p, q):
    """(kind, probability) of the likeliest medium: pixel art at p, each other
    kind at (1 - p) * its share, so a 0.45 image with its best other kind at
    half is still pixel art."""
    j = q.argmax(1)
    other = (1 - p) * q[np.arange(len(q)), j]
    return (np.where(p >= other, PIXEL, np.asarray(m["kinds"], object)[j]),
            np.maximum(p, other))


def score(db, m, name, ids, chunk=20_000):
    """Write both prediction rows for `ids`, in their order, a chunk per
    commit, and `stats.notpix` with them. Yields (done, total, chunk ids, p, q).

    The third write is why `notpix` left `STAGES`: `_x` computes its score as a
    by-product, so a second GPU pass over the same vectors bought nothing. The
    column keeps its own scale, because five readers are calibrated on it -
    `notpix.FLOOR`, the attrs deck's gate, `/label?q=notpix`'s order, dither's
    stipple footprint, and generation.md.
    """
    for done, part, V, gone in suspects.chunks(db, ids, chunk):
        if part:
            p, q, zs = predict(m, V)
            kinds, conf = top(m, p, q)
            now = utcnow()
            db.executemany(
                pg.FACT,
                [(i, PIX, SOURCE, name, float(a), now) for i, a in zip(part, p)]
                + [(i, KIND, SOURCE, str(v), float(c), now)
                   for i, v, c in zip(part, kinds, conf)])
            # upsert: `image_stats` holds fourteen other measured columns
            db.executemany(
                "INSERT INTO image_stats (image_id, notpix) VALUES (?,?)"
                " ON CONFLICT (image_id) DO UPDATE SET notpix=EXCLUDED.notpix",
                [(int(i), float(v)) for i, v in zip(part, zs)])
            # `pix_conf` is the captioners' gate (pg.GATE) and `medium_at` is
            # this stage's pending set. A predicate a partial index can answer
            # has to live on the row it filters, so the fact is written twice -
            # once as a fact, once as the column that filters by it - and both
            # in this transaction.
            db.executemany(
                "UPDATE images SET pix_conf=?, medium_at=? WHERE id=?",
                [(float(a), now, i) for i, a in zip(part, p)])
        else:
            p, q = np.empty(0), np.empty((0, len(m["kinds"])))
        if gone:
            # stamped embedded with no vector: back to `embed-image`, or the
            # row pends here forever (bg.scene_write's rule)
            db.execute("UPDATE images SET embedded_at = NULL WHERE id = ANY(?)", (gone,))
        db.commit()
        yield done, len(ids), part, p, q


def run(db, limit=None):
    """The pipeline's half: score embedded images the latest round has not.
    Yields (done, total). A new round rescores the whole corpus itself."""
    done = models()
    if not done:
        return
    rows = db.execute(dupes.first(
        "SELECT id FROM images i", pg.pending("medium"), limit)).fetchall()
    for d, t, *_ in score(db, load(done[-1]), done[-1], [r[0] for r in rows]):
        yield d, t


def pending(db):
    """Cards on live images with no medium answered yet."""
    return db.execute(
        "SELECT count(*) FROM image_facts f JOIN images i ON i.id = f.image_id"
        " WHERE f.attr = ? AND i.human_medium IS NULL AND i.state = 'live'",
        (CARD,)).fetchone()[0]


def next_round(db):
    """Fit, freeze as the next v<N>, rescore the corpus and deal its deck.
    Returns (name, cards), or None while a round runs or cards are unanswered."""
    got = suspects.open_round(MODELS, LOCK, lambda: pending(db), models)
    if not got:
        return None
    lock, name, _ = got
    with lock:
        m = fit(db)
        (MODELS / f"{name}.json").write_text(json.dumps(m))
        m = load(name)
        ids = [r[0] for r in db.execute(
            "SELECT id FROM images WHERE state = 'live'"
            " AND embedded_at IS NOT NULL ORDER BY id")]
        got, P, Q = [], [], []
        t0 = time.time()
        for d, t, part, p, q in score(db, m, name, ids):
            got += part
            P.append(p)
            Q.append(q)
            print(f"\r  scored {d:,}/{t:,} ({d / (time.time() - t0):,.0f}/s)", end="", flush=True)
        print()
        return name, deal(db, m, name, np.array(got), np.concatenate(P), np.vstack(Q))


def deal(db, m, name, ids, p, q, seed=None):
    """Write the round's cards. Starved kinds first, so `_pick` keeps them whole."""
    rng = np.random.default_rng(len(models()) if seed is None else seed)
    seen = set(labels(db)) | {i for i, in db.execute(
        "SELECT id FROM images WHERE human_medium IS NOT NULL"
        " UNION SELECT image_id FROM image_facts WHERE attr = ?", (CARD,))}
    family = suspects._families(db, ids)
    # a recolour's medium is its family's: one answer settles all of them
    held = {f for r, f in family.items() if int(ids[r]) in seen}
    fresh = np.array([int(i) not in seen and family.get(r) not in held
                      for r, i in enumerate(ids)], bool)
    rows = np.flatnonzero(fresh)
    other = rows[p[rows] < 0.5]
    strata = []
    # ponytail: a kind under MIN_KIND has no column, so nothing here can find
    # one; the zero-shot cosine to its MEDIA name is the fallback if one stalls
    for j, k in enumerate(m["kinds"]):
        if m["counts"].get(k, 0) < KIND_TARGET:
            s = (1 - p[rows]) * q[rows, j]
            strata.append((f"{name}:kind:{k}", rows[np.argsort(-s)[:KIND_POOL]], KIND_CARDS))
    strata.append((f"{name}:pixel", rows[np.argsort(np.abs(p[rows] - 0.5))[:POOL]], PIX_CARDS))
    if len(other) and q.shape[1] > 1:
        srt = np.sort(q[other], 1)
        strata.append((f"{name}:margin", other[np.argsort(srt[:, -1] - srt[:, -2])[:POOL]],
                       MARGIN_CARDS))
    strata.append((f"{name}:random", rows, RANDOM_CARDS))
    picks = suspects._pick(strata, rng, family)
    kinds, _ = top(m, p, q)
    added = pg.deal(db, CARD, [
        (ids[r], "probe:siglip2", {"stratum": s, "p": w, "model": name,
                                   "pix": float(p[r]), "kind": str(kinds[r])})
        for r, (s, w) in picks.items()], rng)
    print(f"{name}: {added} cards dealt from {len(rows):,} unanswered images")
    return added


def tally(db):
    """[(stratum, answered, not pixel art, round's top kind right)] over every
    round, the round prefix dropped. Only `random` is a corpus rate; the rest
    are where the model was sent to be wrong."""
    by = {}
    for v, hm in db.execute(
            "SELECT p.value, i.human_medium FROM image_facts p JOIN images i"
            " ON i.id = p.image_id WHERE p.attr = ? AND i.human_medium IS NOT NULL"
            " AND i.human_medium <> 'unclear'", (CARD,)):
        c = json.loads(v)
        s = by.setdefault(c["stratum"].split(":", 1)[1], [0, 0, 0])
        s[0] += 1
        s[1] += fold(hm) != PIXEL
        s[2] += hm == c["kind"]
    return [(k, *v) for k, v in sorted(by.items())]


# --- the gate: what the captioners skip, and when it may be retired ----------
# P(pixel art) under which an image skips the captioners (owner, 2026-09-15).
# Family-grouped out-of-fold on 6,663 answers, 0.05 flags 965 of which 22 (2.3%)
# were pixel art and catches 65% of the not-pixel-art; held out whole, r/PixelArt
# 5.0%, r/IndieDev 1.7%, hf:opengameart 10% of a 68-image cut. So a skip, and
# not a retirement, until `:gate` cards say otherwise (retire_gate).
GATE = 0.05
GATE_CARDS = 110

# The retirement cut, which is a different question from the skip above and is
# kept as its own constant for that reason: GATE is what the captioners may
# cheaply miss, RETIRE is what we are willing to lose forever. The owner's
# criterion is recall, not precision - borderline counts as retirable, so the
# only cost that matters is strict pixel art - and the budget is LOSS of the
# corpus's pixel art, quoted on the 95% *upper* bound of each band's rate
# (2026-09-21). Measured per band over 2,982 answered `:gate` cards, the whole
# 0.05-0.5 range costs 288,572 = 4.52% of the corpus's pixel art, so 0.5 is the
# *highest* EDGES boundary that clears and it is what fired: 1,788,820 retired
# on 2026-09-22 (docs/measured/bookkeeping.md § 14ej). The 0.15 entry 76 charged
# was a 97-card artefact - at that width the bands could not tell 0.15 from 0.4.
# EDGES must contain RETIRE, because a band is the unit the rate is estimated on.
RETIRE = 0.5
LOSS = 0.05
EDGES = (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)


def _gated(db, before=None, cut=None, floor=None):
    """Live images the gate holds back that no person has answered; with
    `before`, only those ingested and scored by then.

    `cut` is a tighter threshold than `GATE` for a deal: 263 cards at 0.05
    bound the not-pixel-art share at 0.881 against suspects.BAR's 0.95, and the
    same answers re-read at 0.01 are 42/42 clean - short on count, not on
    cleanliness (2026-09-21). So the fallback entry 76 names is another deck
    lower down, not a retune of the head."""
    at = "" if before is None else " AND i.added_at <= ? AND p.at <= ?"
    # `floor` deals a band rather than a prefix: the sub-0.05 pool costs at most
    # 0.33% of the corpus's pixel art to retire, so the 95%-recall budget is
    # nowhere near spent and the cut can only be chosen from answers *above*
    # the current gate (2026-09-21).
    lo = "" if floor is None else " AND p.conf >= ?"
    return [i for i, in db.execute(
        "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
        " WHERE p.attr = ? AND p.conf < ? AND i.human_medium IS NULL"
        " AND i.state = 'live'" + lo + at,
        (PIX, GATE if cut is None else cut)
        + ((floor,) if floor is not None else ())
        + ((before, before) if before is not None else ()))]


def deal_gate(db, n=GATE_CARDS, seed=0, cut=None, floor=None):
    """Uniform cards over what the gate holds back: the cohort `retire_gate`
    reads, dealt into the medium deck under the latest round's `:gate`."""
    name = models()[-1]
    have = {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = ?", (CARD,))}
    have |= set(labels(db))
    pool = [i for i in _gated(db, cut=cut, floor=floor) if i not in have]
    rng = np.random.default_rng(seed)
    pick = rng.choice(pool, min(n, len(pool)), replace=False) if pool else []
    p = dict(db.execute("SELECT image_id, conf FROM image_facts WHERE attr = ?"
                        " AND image_id = ANY(?)", (PIX, [int(i) for i in pick])))
    added = pg.deal(db, CARD, [
        (i, "probe:siglip2", {"stratum": f"{name}:gate", "p": 1.0, "model": name,
                              "pix": p.get(int(i)), "kind": "gate",
                              "cut": GATE if cut is None else cut, "floor": floor})
        for i in pick], rng)
    print(f"{name}: {added} gate cards from {len(pool):,} held-back images"
          f" below p={GATE if cut is None else cut}"
          + ("" if floor is None else f" and at or above p={floor}"))
    return added


def deal_random(db, n=200, seed=1):
    """Uniform cards over live embedded images no person has answered: the
    `:random` stratum `_pixpop` reads, dealt fresh (TODO entry 76) because the
    older ones predate `borderline` and so overstate the pixel art denominator.
    Every unanswered card is reshuffled with them, so a half-answered session
    covers every cohort still waiting."""
    name = models()[-1]
    have = {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = ?", (CARD,))}
    pool = [i for i, in db.execute(
        "SELECT id FROM images WHERE state = 'live' AND embedded_at IS NOT NULL"
        " AND human_medium IS NULL") if i not in have]
    rng = np.random.default_rng(seed)
    pick = rng.choice(pool, min(n, len(pool)), replace=False)
    p = dict(db.execute("SELECT image_id, conf FROM image_facts WHERE attr = ?"
                        " AND image_id = ANY(?)", (PIX, [int(i) for i in pick])))
    now = utcnow()
    added = suspects._insert(db, [
        (int(i), CARD, json.dumps({"stratum": f"{name}:random", "p": 1.0, "model": name,
                                   "pix": p.get(int(i)), "kind": "random"}), 0.0, "siglip2", now)
        for i in pick])
    db.execute("UPDATE image_facts f SET conf = random() * 10000 FROM images i"
               " WHERE f.attr = ? AND i.id = f.image_id AND i.human_medium IS NULL",
               (CARD,))
    db.commit()
    print(f"{name}: {added} random cards from {len(pool):,} unanswered live images")
    return added


def gate_loss(db, cut=RETIRE):
    """What retiring everything under `cut` costs in pixel art.

    Returns (bands, lost, lost_hi, pixpop), where `bands` is one
    (lo, hi, cards, pixel art, rate_hi, pool) row per EDGES band under `cut`.
    The `:gate` cards are a stratified sample of the held-back pool, so each
    band's rate is scaled by that band's live population rather than pooled -
    pooling would weight 0.0-0.01, where we dealt hardest, like 0.2-0.35, where
    pixel art is fifty times commoner.
    """
    pix = {}                                    # the card's score at deal time
    for v, hm, at in db.execute(
            "SELECT p.value, i.human_medium, (SELECT max(a.at) FROM answers a"
            "  WHERE a.image_id = p.image_id AND a.task = 'medium')"
            " FROM image_facts p JOIN images i ON i.id = p.image_id WHERE p.attr = ?", (CARD,)):
        c = json.loads(v)
        if c["stratum"].endswith(":gate") and hm is not None and c.get("pix") is not None:
            pix.setdefault(_band(c["pix"]), []).append(lost_art(hm, at))
    bands, lost, lost_hi = [], 0.0, 0.0
    for lo, hi in zip(EDGES, EDGES[1:]):
        if hi > cut:
            break
        got = pix.get(lo, [])
        n, k = len(got), sum(h == PIXEL for h in got)
        pool, = db.execute(
            "SELECT count(*) FROM image_facts p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = ? AND p.conf >= ? AND p.conf < ? AND i.state = 'live'",
            (PIX, lo, hi)).fetchone()
        top = dupes.high(k, n)
        bands.append((lo, hi, n, k, top, pool))
        if n:
            lost += k / n * pool
            lost_hi += top * pool
    return bands, lost, lost_hi, _pixpop(db)


def lost_art(hm, at):
    """PIXEL when the gate retiring this answered image loses pixel art the
    budget caps. Since TRUE_SINCE that is TRUE only: a plain "pixel art" is
    then the edge of the medium, which the owner is fine to lose. An answer
    from before it could not say which, so it counts - the loss stays an
    upper bound. An answer with no log row predates the log: also counted."""
    k = fold(hm)
    if k == PIXEL and hm != TRUE and at is not None and at >= TRUE_SINCE:
        return BORDER
    return k


def _band(p):
    """The EDGES band `p` falls in, by its lower edge; None above the last."""
    return next((lo for lo, hi in zip(EDGES, EDGES[1:]) if lo <= p < hi), None)


def _pixpop(db):
    """How much pixel art the corpus holds, from the uniform `:random` stratum.

    Its cards predate the borderline value, so some of what they call pixel art
    would now be boundary: this over-counts the denominator and so *understates*
    every loss share below. A fresh random deal under the current vocabulary is
    what fixes it (2026-09-21).
    """
    got = [fold(hm) for v, hm in db.execute(
        "SELECT p.value, i.human_medium FROM image_facts p"
        " JOIN images i ON i.id = p.image_id WHERE p.attr = ?", (CARD,))
        if json.loads(v)["stratum"].endswith(":random") and hm is not None]
    live, = db.execute("SELECT count(*) FROM images WHERE state = 'live'").fetchone()
    return sum(h == PIXEL for h in got) / len(got) * live if got else 0.0


def retire_gate(db, apply=False, cut=RETIRE):
    """Retire everything under `cut`, once the gate cards bound the pixel art
    it costs below LOSS of the corpus's. Returns (bands, lost_hi, share, retired).
    """
    bands, lost, lost_hi, pixpop = gate_loss(db, cut)
    share = lost_hi / pixpop if pixpop else 1.0
    if share > LOSS or not apply:
        return bands, lost_hi, share, 0
    from . import ingest
    keep = {i for i, (y, _) in labels(db).items() if y == 1}
    # `restore` clears the reason, so without this a row someone brought back
    # is retired again by the next daily pass (run-all.sh's pad-gate) and
    # `pad restore` stops being the undo. Once retired here is once.
    keep |= {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = ?",
                                    (RETIRED,))}
    # ...and a dealt `:gate` card waits for its answer: the daily pass deals
    # the arrivals it is about to retire, so the bound keeps being measured on
    # what the scrapers bring now rather than on cards from 2026-09, and the
    # deck does not serve a retired image (9,073 such cards sat unanswerable).
    keep |= {i for i, v in db.execute("SELECT image_id, value FROM image_facts WHERE attr = ?",
                                      (CARD,)) if json.loads(v)["stratum"].endswith(":gate")}
    why = f"medium:{models()[-1]}:gate p<{cut}, {share:.1%} of pixel art at 95% ub"
    done = 0
    # Every held-back image, not only the ones the deal saw: the bound here is
    # a rate per band against that band's live population, so an image the
    # scrapers added after the deal is covered by the same rate. (The old
    # precision bound was a statement about one dealt pool and was not - hence
    # the `before=dealt` this replaces.)
    for i in _gated(db, cut=cut):
        row = db.execute("SELECT * FROM images WHERE id = ? AND state = 'live'",
                         (i,)).fetchone()
        if row and i not in keep:
            # batched: a per-row commit is an fsync, hours over 400k rows
            ingest.retire(db, row, why, commit=False)
            db.execute(pg.FACT, (i, RETIRED, "medium", why, None, utcnow()))
            done += 1
            if done % 500 == 0:
                db.commit()
            if done % 20000 == 0:
                print(f"  retired {done:,}", flush=True)
    db.commit()
    return bands, lost_hi, share, done

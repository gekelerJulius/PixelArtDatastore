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
import json
import re
import datetime
import time
from collections import Counter

import numpy as np

from . import db as dbmod
from . import dupes, notpix, pg, suspects

PIX, KIND, CARD = "medium:pixel", "medium:kind", "medium:card"
MODELS = dbmod.STORE / "medium_models"
LOCK = dbmod.STORE / "medium_round.lock"
PIXEL = "pixel art"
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
# anything on top, so they stay out (docs/measured/embedder.md § 4g).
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


def labels(db):
    """{image_id: (1 pixel art / 0 not, kind or None)} from a person's answers.

    Weakest first, each later source overriding: a suspects keep says pixel
    art only by default - `p` was one keystroke away - and `human_medium`
    names the kind outright. 'unclear' removes the image rather than voting:
    `label_save` writes it as is_pixel_art = 0, which is not what it means.
    """
    got = {}
    for i, in db.execute("SELECT image_id FROM verdicts WHERE model = ANY(?)"
                         " GROUP BY image_id HAVING bool_and(ok)", (list(DECKS),)):
        got[i] = (1, None)
    for i, ok in db.execute("SELECT image_id, ok FROM verdicts WHERE model = 'is_pixel_art'"):
        got[i] = (int(ok), None)
    for i, in db.execute("SELECT image_id FROM verdicts WHERE model LIKE '%:notpix'"):
        got[i] = (0, None)
    for i, k in db.execute("SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"):
        if k == "unclear":
            got.pop(i, None)
        else:
            got[i] = (int(k == PIXEL), k)
    return got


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


def fit(db, report=True):
    """A frozen round as plain JSON: the booster as LightGBM text, the kind
    head as numbers, and the prompt vectors, so scoring never loads a tower."""
    from . import embed

    lab = labels(db)
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    print(f"  {len(ids):,} answered images with a vector ({len(lab) - len(ids)} without)", flush=True)
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    m = {"prompts": prompts()}
    m["text"] = embed.query_text(m["prompts"])
    X = _x(m, V)
    y = np.array([lab[i][0] for i in ids])
    kind = np.array([lab[i][1] or "" for i in ids])
    counts = Counter(str(k) for k in kind if k not in ("", PIXEL))
    rows = np.isin(kind, [k for k, n in counts.items() if n >= MIN_KIND])
    pix = _pix_head().fit(X, y)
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
    for k in range(0, len(ids), chunk):
        got = suspects.fetch(db, ids[k:k + chunk])
        part = [i for i in ids[k:k + chunk] if i in got]
        if part:
            p, q, zs = predict(m, np.stack([got[i] for i in part]))
            kinds, conf = top(m, p, q)
            now = datetime.datetime.now(datetime.UTC)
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
            db.commit()
        else:
            p, q = np.empty(0), np.empty((0, len(m["kinds"])))
        yield min(k + chunk, len(ids)), len(ids), part, p, q


def run(db, limit=None):
    """The pipeline's half: score embedded images the latest round has not.
    Yields (done, total). A new round rescores the whole corpus itself."""
    done = models()
    if not done:
        return
    rows = db.execute(
        f"SELECT id FROM images i WHERE {pg.pending('medium')}"
        f" ORDER BY {dupes.last()}"
        + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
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
    now, order = datetime.datetime.now(datetime.UTC), rng.permutation(len(picks))
    added = suspects._insert(db, [
        (int(ids[r]), CARD, json.dumps({"stratum": s, "p": w, "model": name,
                                        "pix": float(p[r]), "kind": str(kinds[r])}),
         float(k), "siglip2", now)
        for k, (r, (s, w)) in zip(order, picks.items())])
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
        s[1] += hm != PIXEL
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


def _gated(db, before=None):
    """Live images the gate holds back that no person has answered; with
    `before`, only those ingested and scored by then."""
    at = "" if before is None else " AND i.added_at <= ? AND p.at <= ?"
    return [i for i, in db.execute(
        "SELECT p.image_id FROM image_facts p JOIN images i ON i.id = p.image_id"
        " WHERE p.attr = ? AND p.conf < ? AND i.human_medium IS NULL" + at,
        (PIX, GATE) + ((before, before) if before is not None else ()))]


def deal_gate(db, n=GATE_CARDS, seed=0):
    """Uniform cards over what the gate holds back: the cohort `retire_gate`
    reads, dealt into the medium deck under the latest round's `:gate`."""
    name = models()[-1]
    have = {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = ?", (CARD,))}
    have |= set(labels(db))
    pool = [i for i in _gated(db) if i not in have]
    rng = np.random.default_rng(seed)
    pick = rng.choice(pool, min(n, len(pool)), replace=False) if pool else []
    p = dict(db.execute("SELECT image_id, conf FROM image_facts WHERE attr = ?"
                        " AND image_id = ANY(?)", (PIX, [int(i) for i in pick])))
    now = datetime.datetime.now(datetime.UTC)
    added = suspects._insert(db, [
        (int(i), CARD, json.dumps({"stratum": f"{name}:gate", "p": 1.0, "model": name,
                                   "pix": p.get(int(i)), "kind": "gate"}), float(k), "siglip2", now)
        for k, i in zip(rng.permutation(len(pick)), pick)])
    print(f"{name}: {added} gate cards from {len(pool):,} held-back images")
    return added


def retire_gate(db, apply=False):
    """Retire everything the gate holds back, once its cards bound the share
    that is not pixel art at suspects.BAR. Returns (answered, not pixel art,
    lower bound, retired)."""
    got, dealt = [], None
    for v, hm, at in db.execute(
            "SELECT p.value, i.human_medium, p.at FROM image_facts p JOIN images i ON i.id = p.image_id"
            " WHERE p.attr = ?", (CARD,)):
        if json.loads(v)["stratum"].endswith(":gate"):
            dealt = at if dealt is None else max(dealt, at)
            if hm is not None and hm != "unclear":
                got.append(hm)
    n, k = len(got), sum(h != PIXEL for h in got)
    lo = dupes.low(k, n) or 0.0
    if lo < suspects.BAR or not apply:
        return n, k, lo, 0
    from . import ingest
    keep = {i for i, (y, _) in labels(db).items() if y == 1}
    done = 0
    # Only the population the cards were drawn from. The scrapers kept feeding
    # the gate after the deal: 4,088 of 20,258 held back on 2026-09-15 arrived
    # later (Arctic's IndieDev and gamedevscreens, Spriters' game rips), and 60
    # more were re-scored. The bound says nothing about those; a later deal does.
    for i in _gated(db, before=dealt):
        row = db.execute("SELECT * FROM images WHERE id = ? AND state = 'live'",
                         (i,)).fetchone()
        if row and i not in keep:
            ingest.retire(db, row, f"medium:{models()[-1]}:gate, {k}/{n} gate cards not pixel art")
            done += 1
            if done % 500 == 0:
                db.commit()
    db.commit()
    return n, k, lo, done

"""The reject_suspects deck: which images a rule may one day retire without asking.

Entry 35 measured one ranking at its top (§ 14ck). This calibrates rules
against a person's keep/reject, to an exact 95% lower bound on precision of
0.95 - two-sided, as `dupes.low` reads it, so 72 clean cards and not 59. Only a
rule that has cleared that bar on *both* of its independent looks retires
anything (`retire_fires`), and then only the ids a dry run already wrote out.

The pilot spread cards over depth bands of each tail to find where precision
falls off; its strata are not the images a cutoff would take, so a binomial
interval over them is not that cutoff's precision. It found that no single axis
and no cosine cutoff can pass, and that a logistic over all of them ranks best
held out (§ 14cl). So the deck became a loop, `next_round`:

  fit the logistic on every answer so far, freeze it as v<N> with a threshold
  at its top TOP_FIRE, and deal a deck: a certification sample of that fire
  set, cards drawn wherever the fresh score sits nearest 0.5, and uniform
  random cards.

A person rejects what they would reject anyway, so the filtering happens by
hand while the rule learns. The top band doubles as the certification: it is a
uniform sample, by cards the fit never saw, of exactly where the frozen rule
fires among images nobody has answered - which is the set an automatic filter
would act on. A rule's first pass is the tally's `v<N>:top` row. One pass out
of several rounds is the luckiest of several looks, so a rule is only a
candidate once it clears the bar twice: the round after a first pass also
carries `certify:v<N>`, a fresh draw for the *unchanged* rule, read on its
`fresh` row.

The rest of the deck used to be fixed rank bands (`RANK_BINS`), chasing a
crossover measured once against one model's ranking. That goes stale the
moment a round changes the ranking, and it never spoke to corpus-wide
accuracy - only to one cutoff's precision. `UNCERTAIN_CARDS` (2026-09-12)
draws instead wherever the *current* fit is least sure, corpus-wide, which
follows the boundary as it moves and spends cards on the model's actual
weak points rather than one historical band.

Two things are snapshotted rather than read later, because `ingest.retire`
deletes them: the image's `stats` row and its vector's cosine. A card's
features and path are written into its `image_probes` row when it is drawn -
the table `retire` leaves alone, as `notpix.like_rejects` already relies on.
The path is what lets a future head re-embed a rejected card's file.
"""
import fcntl
import json
import os
import time

import numpy as np

from . import db as dbmod
from . import outliers

ATTR = MODEL = "reject_suspect"     # image_probes.attr and verdicts.model
REFS = dbmod.STORE / "suspect_refs.npz"
COS = dbmod.STORE / "suspect_cos.npz"
MODELS = dbmod.STORE / "suspect_models"
LOCK = dbmod.STORE / "suspect_round.lock"
BAR = 0.95

# Cards per (side, depth band), from a person's walk of the /outliers views on
# 2026-09-11: "many" rejects on dom_share, "a lot" on brightness and luma_range,
# "some" on the 2s, "a few" on the 1s. contrast and area yielded none and get no
# cards; their z is still snapshotted, as a control for the logistic.
WEIGHT = {"dom_share": 4, "brightness": 3, "luma_range": 3, "sat_std": 2,
          "cast_rg": 2, "hue_conc": 2, "edge_density": 2, "aspect": 2,
          "n_colors": 2, "emb_iso": 2, "colorfulness": 1, "noise": 1}
COS_CARDS = 8       # per depth band of cosine to the nearest frozen reject
RANDOM_CARDS = 20   # uniform over the population: keeps the fit off one pattern
# Rank bands inside a tail, log-spaced. The directions are not assumed: both
# sides are drawn, because the rejects that would have said which side were
# retired with their stats rows.
BANDS = (0, 300, 3000, 30000)

# A round's rule fires on its top TOP_FIRE by score. A size and not a score:
# a probability from a fit on a few hundred tail-heavy cards is not calibrated,
# and a fixed size keeps each round's certification about the same question.
# The threshold it lands on is frozen with the model, so the rule transfers to
# images scored later.
TOP_FIRE = 5_000
# lb 0.95 two-sided is 72/72 clean, 109/110 with one miss, 140/142 with two.
# Shrunk from 150 on 2026-09-12: the deck stopped being top-heavy (see
# UNCERTAIN_CARDS below), so the certification cohort only needs to keep its
# one-miss tolerance, not its old margin for two - 110/110 clean is 0.9670,
# 109/110 is 0.9504.
TOP_CARDS = 110
MID_CARDS = 20      # ranks TOP_FIRE..4*TOP_FIRE: where the next threshold moves

# RANK_BINS/BIN_CARDS are retired from dealing as of 2026-09-12 but stay
# defined: `tally` still pools historical `v<N>:rank:<a>` rows under them
# (tests/test_suspects_bins.py), and § 14cr/14cs cite the edges. They fixed a
# problem that no longer exists - the crossover a fixed rank band chases moves
# every time the ranking model changes, so a static edge answers last round's
# question. UNCERTAIN_CARDS below asks the live model where *it* is unsure,
# which follows the boundary instead of guessing where it used to be.
RANK_BINS = (0, 100_000, 300_000, 500_000, 700_000, 900_000, None)   # None = to the end
BIN_CARDS = 40      # 40 clean is lb 0.912; a bin at the bar tops up over rounds

# Corpus-wide uncertainty sampling, replacing the rank bins above. A person
# asked to improve the model everywhere, not just certify one cutoff (2026-
# 09-12) - the old deck spent 240 of its 410 cards on rank bands anchored to a
# crossover measured once, which goes stale as soon as a round changes the
# ranking. Scoring every fresh image and drawing where |p - 0.5| is smallest
# instead follows wherever the *current* model's boundary actually sits, so
# every card buys information regardless of which corpus rank it lands at.
# UNCERTAIN_POOL is wider than the card count so the draw is a uniform sample
# of "near the boundary" rather than literally the single closest points,
# which would repeat near-identical cards round to round as scores barely move.
UNCERTAIN_POOL = 1_400
UNCERTAIN_CARDS = 280
# The other side of the cut (2026-09-12). Every stratum above asks about images
# the model suspects, so nothing measured whether what it would *keep* is clean
# - and the rank-900k bins said it was not, 6/120 rejected. `:keep` is uniform
# over the KEEP_POOL lowest scores and certifies that tail: 300 clean cards
# pooled bound its reject rate at 1.2%. `:rejectable` is uniform over every
# score >= 0.5, not the TOP_FIRE cut `:top` already samples, so a keep marked
# there is a direct counter-example anywhere on the model's reject side.
KEEP_POOL = 100_000
KEEP_CARDS = 40
REJECTABLE_CARDS = 40
# never filled (raw is NaN on every row), so its z is a constant imputation
SKIP = {"cap_iso"}

# Our own feature, not an `outliers` axis: the size of the *drawing*, where
# `area` is the size of the canvas. A linear model over {log area, alpha_ratio}
# cannot represent it - area is log-scaled and alpha_ratio is not, so 0.99 ->
# 0.999 alpha is ten times less sprite and 0.009 of what the fit sees, which is
# what alpha_ratio's near-dead +0.086 in v8 looked like from the inside. Worth
# 2.15x the fire set at the same held-out cut: 17,979 -> 38,642 unanswered
# images at precision 0.99 (§ 14cn, probes/suspects_features.py). It stays here
# rather than in AXES because `/outliers` is a different question and every
# axis there is one SQL expression, which this is not.
DERIVED = "opaque_area"


def _opaque(area, alpha_ratio):
    """log pixels actually drawn on. alpha_ratio reaches 1.0, so clamp."""
    return np.log10(np.maximum(np.asarray(area, float) *
                               (1 - np.asarray(alpha_ratio, float)), 1.0))

# Hand-written rules for `certify`. A rule takes (z, raw, cos) - axis -> value
# dicts and the cosine to the nearest frozen reject - either as corpus-wide
# arrays or as one card's snapshot, so one predicate both enumerates the live
# fire set and re-reads a card whose image the deck has since retired. A round's
# frozen model is a rule under its own name (`rule`), e.g. `--certify v2`.
#   "dom_share>=6": lambda z, raw, cos: z["dom_share"] >= 6,
RULES = {}


def freeze(db, reason="manual_review", model_name="siglip2"):
    """(paths, sha256s, vectors) of the reference rejects, embedded once.

    Frozen before the deck opens: a reject the deck makes would otherwise join
    the set and score 1.0 against itself. Embeds the *original* file, as
    `like_rejects` does - `rejects` no longer knows the id its cleaned PNG was
    named by.
    """
    from . import embed

    if REFS.exists():
        z = np.load(REFS)
        return list(z["paths"]), set(z["sha"]), z["vecs"]
    sha = dict(db.execute("SELECT path, sha256 FROM rejects WHERE reason LIKE ?",
                          (reason,)).fetchall())
    paths, vecs = [], []
    for got, v in embed.image_batches(list(sha), model_name=model_name):
        paths += got
        vecs.append(v)
        print(f"  embedded {len(paths)}/{len(sha)} rejects", flush=True)
    vecs = np.vstack(vecs).astype(np.float32)
    np.savez(REFS, paths=paths, sha=[sha[p] or "" for p in paths], vecs=vecs,
             at=time.time())
    return paths, {sha[p] for p in paths}, vecs


def nearest(db, refs, ids, chunk=50_000):
    """{image_id: (cosine, path of the nearest frozen reject)}, from a cache.

    The references are frozen, so an image's cosine never changes and a round
    only pays for images embedded since the last one. Reading every vector is
    104s on cores 8-19 before any arithmetic, which is what would make an
    automatic round cost minutes instead of `scores`' 19s.
    """
    paths, _, rv = refs
    at = float(np.load(REFS)["at"])
    got = {}
    if COS.exists():
        c = np.load(COS)
        if float(c["refs_at"]) == at:       # a re-freeze invalidates every row
            got = dict(zip(c["ids"].tolist(), zip(c["cos"].tolist(), c["near"].tolist())))
    want = set(map(int, ids)) - got.keys()
    if want:
        if len(want) > 100_000:     # one scan beats a hundred thousand lookups
            rows = db.execute("SELECT image_id, embedding FROM emb_image")
        else:
            w = sorted(want)
            rows = (r for k in range(0, len(w), 500) for r in db.execute(
                "SELECT image_id, embedding FROM emb_image WHERE image_id IN"
                f" ({','.join('?' * len(w[k:k + 500]))})", w[k:k + 500]))
        bid, buf = [], []

        def flush():
            v = np.frombuffer(b"".join(buf), np.float32).reshape(len(buf), -1)
            s = (v / np.linalg.norm(v, axis=1, keepdims=True)) @ rv.T
            got.update(zip(bid, zip(s.max(1).tolist(), s.argmax(1).tolist())))
            print(f"  cosine to frozen rejects: {len(got):,} cached", flush=True)
            bid.clear()
            buf.clear()

        for i, e in rows:
            if i in want:
                bid.append(i)
                buf.append(e)
                if len(buf) == chunk:
                    flush()
        if buf:
            flush()
        k = np.fromiter(got, np.int64, len(got))
        np.savez(COS, ids=k, cos=np.array([got[i][0] for i in k], np.float32),
                 near=np.array([got[i][1] for i in k], np.int32), refs_at=at)
    return {i: (c, paths[j]) for i, (c, j) in got.items()}


def vectors(db, ids, chunk=500):
    """{image_id: vector} from the live table and the retired one.

    Both tables store the same L2-normalised float32 that `embed._norm` wrote.
    `emb_retired` is the half that matters: a rejected image's vector lives
    there and nowhere else, and it is the positive class every fit here needs
    (entry 44). A historical card's snapshot never carried its vector and never
    will, so this join by id is how a frozen rule is replayed on one.
    """
    got = {}
    ids = sorted(ids)
    # A store built without the vector tables is not an error here: a
    # scalar-only rule replays on a card with no vector exactly as it always
    # did, and a vector rule still fails loudly further on (`score` raises when
    # `vdim` is set and `vec` is None). Without this guard `certify` began
    # dying in the offline suite, which CLAUDE.md requires stay runnable while
    # the pipeline holds the card - and the fix belongs here, not in the tests.
    have = {n for n, in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN"
        " ('emb_image', 'emb_retired')")}
    for tbl in ("emb_image", "emb_retired"):
        if tbl not in have:
            continue
        for k in range(0, len(ids), chunk):
            part = ids[k:k + chunk]
            for i, e in db.execute(
                    f"SELECT image_id, embedding FROM {tbl} WHERE image_id IN"
                    f" ({','.join('?' * len(part))})", part):
                got.setdefault(i, np.frombuffer(e, np.float32))
    return got


def _features(db, refs):
    """(ids, z, names, raw, near, ok) over every scored image.

    `ok` is the population every rule here is defined on, and a pipeline
    filter would have to fire on the same one for the bound to transfer:
    embedded (the cosine needs a vector), every raw feature measured (`scores`
    imputes a missing one as the median, which is "average", not "unknown" -
    2.6% of rows lack the colour stats), and not a byte copy of a frozen
    reject - that is already a policy (ingest.retire_copies), and 40 of entry
    35's top 100 were exactly that, so a rule certified on them would be
    measuring the policy.
    """
    iso = db.execute("SELECT avg(emb_iso IS NOT NULL) FROM stats").fetchone()[0] or 0
    if WEIGHT.get("emb_iso") and iso < 0.9:
        # a tail over the filled slice is a tail of that slice: _robust fits
        # the median and scale on whatever is not NaN
        raise RuntimeError(f"emb_iso is filled on {iso:.1%} of stats rows; run "
                           "`pad outliers --iso` first")
    ids, _, z, names, raw = outliers.scores(db)
    print(f"  scored {len(ids):,} images", flush=True)
    near = nearest(db, refs, ids)
    sha = dict(db.execute("SELECT id, sha256 FROM images"))
    measured = ~np.isnan(raw[:, [j for j, n in enumerate(names) if n not in SKIP]]).any(1)
    # appended after `measured`, not before: it is a function of area and
    # alpha_ratio, which that mask already requires, so it must not narrow the
    # population a second time on its own account.
    # raw log10 in both matrices, not a z-score: `fit` sees only card
    # snapshots and has no corpus median to z against, so the column it trains
    # on has to be the one `score` reads back out of `z`. `cos` is already in
    # that vector as a plain cosine, so the model's features were never all
    # z-scores; the pipeline's own scaler standardises it either way.
    if {"area", "alpha_ratio"} <= set(names):
        col = _opaque(raw[:, names.index("area")], raw[:, names.index("alpha_ratio")])
        names = names + [DERIVED]
        raw = np.column_stack([raw, col])
        z = np.column_stack([z, col])
    ok = measured & np.array([sha.get(int(i)) not in refs[1] and int(i) in near for i in ids])
    return ids, z, names, raw, near, ok


def _group(row):
    """Where an image came from, as a rule could name it: the OpenGameArt
    submission, the subreddit, else the source. The submission and not the
    source, because `hf:opengameart` holds both the packs a person rejects
    half of and the ones they want (§ 14cm)."""
    m = json.loads(row["meta"] or "{}")
    return m.get("url") or m.get("sub") or row["source"]


def group_ids(db, key):
    """The live images in one group."""
    return {i for i, in db.execute(
        "SELECT id FROM images WHERE coalesce(json_extract(meta, '$.url'),"
        " json_extract(meta, '$.sub'), source) = ?", (key,))}


def _card(db, ids, r, z, names, raw, near, **extra):
    """(image_id, value) for row r: its features, as `retire` will not keep them."""
    i = int(ids[r])
    row = db.execute("SELECT path, source, meta FROM images WHERE id = ?", (i,)).fetchone()
    return i, json.dumps({
        **extra, "path": row and row["path"], "group": row and _group(row),
        "cos": near[i][0], "near": near[i][1],
        "z": dict(zip(names, map(float, z[r]))),
        "raw": {n: (None if np.isnan(x) else float(x)) for n, x in zip(names, raw[r])}})


def _bands(order, cards, rng):
    """(band index, drawn positions, inclusion probability) per rank band."""
    for b, (lo, hi) in enumerate(zip(BANDS, BANDS[1:])):
        cell = order[lo:hi]
        if len(cell):
            k = min(cards, len(cell))
            yield b, rng.choice(cell, k, replace=False), k / len(cell)


def _insert(db, rows):
    before = db.total_changes
    db.executemany("INSERT OR IGNORE INTO image_probes VALUES (?,?,?,?,?,?)", rows)
    db.commit()
    return db.total_changes - before


def draw(db, seed=0):
    """Write the pilot deck. Returns how many cards were added.

    Additive: an image already holding a card keeps it, so a second draw never
    re-asks or overwrites an answered snapshot.
    """
    ids, z, names, raw, near, ok = _features(db, freeze(db))
    rng = np.random.default_rng(seed)
    picks = {}                                  # row -> (stratum, p)

    def take(rows, stratum, p):
        for r in rows:
            picks.setdefault(int(r), (stratum, p))

    for axis, w in WEIGHT.items():
        j = names.index(axis)
        for side, sign in (("high", 1), ("low", -1)):
            tail = np.flatnonzero(ok & (sign * z[:, j] >= outliers.MILD))
            # ties (dom_share = 1.0, a 1:1 aspect) broken at random, not by id
            order = tail[np.lexsort((rng.random(len(tail)), -sign * raw[tail, j]))]
            for b, rows, p in _bands(order, w, rng):
                take(rows, f"{axis}:{side}:{b}", p)
    cos = np.array([near.get(int(i), (-1.0, ""))[0] for i in ids])
    for b, rows, p in _bands(np.flatnonzero(ok)[np.argsort(-cos[ok])], COS_CARDS, rng):
        take(rows, f"cos:high:{b}", p)
    pool = np.flatnonzero(ok)
    take(rng.choice(pool, RANDOM_CARDS, replace=False), "random", RANDOM_CARDS / len(pool))

    # ponytail: an image in two strata keeps the first one's label and
    # probability, so a later axis in WEIGHT loses that card outright - its
    # band can come out thinner than w (cmd_suspects prints the realised
    # counts). A weighted fit that needs exact inclusion probabilities, or
    # full cells, has to draw per stratum without the setdefault.
    return _insert(db, _deal(db, picks, ids, z, names, raw, near, ATTR, rng))


def draw_uniform(db, n=450, seed=0):
    """Deal n cards drawn uniformly over the whole scored population.

    Entry 45's binding constraint was the size of the unbiased stratum, not the
    model: the paired interval on embedding-minus-scalars was ±0.031 at the 272
    random cards then answered, and resolving the +0.0193 observed needed n≈700
    (§ 14cp). A round trickles `RANDOM_CARDS` = 20 of these, which is 23 rounds
    for the same number, so this deals them in one draw. It did its job - 450
    drawn and answered took the held-out stratum to 754 and the difference came
    out clear of zero (§ 14cq) - and it stays for the next such question, the
    nearest being entry 43's base rate, which wants ~3,000 of the same cards.

    The stratum is `uniform:random`. It ends in `:random` because that suffix
    is what every consumer keys on - `tally`, the label census and
    `probes/suspects_embed` all read it as unbiased with no change. It is
    deliberately *not* `v<N>:random`: `probes/suspects_instrument.profile`
    reads those as a per-round series to test the base rate for drift, and a
    450-card lump inside one round's point would swamp that regression.

    Uniform over `ok`, the population every rule here is defined on, minus
    anyone already answered (their verdict is in the fit already) and anyone
    already holding a card (`_insert` would drop them, and a draw that silently
    lands short is worse than one that never picked them).
    """
    ids, z, names, raw, near, ok = _features(db, freeze(db))
    spent = {i for i, in db.execute(
        "SELECT image_id FROM verdicts WHERE model = ?1"
        " UNION SELECT image_id FROM image_probes WHERE attr = ?1", (ATTR,))}
    pool = np.flatnonzero(ok & ~np.isin(ids, list(spent)))
    if not len(pool):
        print("nothing left to draw from")
        return 0
    rng = np.random.default_rng(seed)
    k = min(n, len(pool))
    picks = {int(r): ("uniform:random", k / len(pool))
             for r in rng.choice(pool, k, replace=False)}
    added = _insert(db, _deal(db, picks, ids, z, names, raw, near, ATTR, rng))
    print(f"uniform draw: {added} cards from {len(pool):,} unanswered and uncarded")
    return added


def _deal(db, picks, ids, z, names, raw, near, attr, rng, **extra):
    """image_probes rows for {row: (stratum, p)}, in a shuffled order: a run of
    one stratum trains the eye."""
    now = time.time()
    order = rng.permutation(len(picks))
    return [(i, attr, v, float(k), "siglip2", now) for k, (r, (s, p)) in zip(order, picks.items())
            for i, v in [_card(db, ids, r, z, names, raw, near, stratum=s, p=p, **extra)]]


def _freeze(pipe, names):
    """A fitted StandardScaler + LogisticRegression as plain numbers, so a
    rule reads the same model after sklearn upgrades and `names` pins the
    feature order rather than whatever order a later `scores` returns."""
    sc, lr = pipe[0], pipe[-1]
    return {"names": list(names), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "b": float(lr.intercept_[0])}


def score(m, z, cos, vec=None):
    """P(reject) under frozen model m, for arrays or one card's scalars.

    `vec` is the image's 1152-d embedding, required by a model that froze with
    one (`vdim`) and ignored by every earlier scalar-only round. The scalar
    block keeps its original standardise-then-dot arithmetic rather than being
    folded into `_linear`'s form: every v1..v17 rule is replayed through here
    to decide what it retires, and a reassociated sum can move a score across
    `m["t"]` in the last bit. Reproducing those byte-for-byte is worth the
    branch.
    """
    ns = len(m["names"])
    x = np.column_stack([np.atleast_1d(np.asarray(z[n], float)) for n in m["names"][:-1]]
                        + [np.atleast_1d(np.asarray(cos, float))])
    t = ((x - m["mean"][:ns]) / m["scale"][:ns]) @ np.asarray(m["coef"][:ns]) + m["b"]
    if m.get("vdim"):
        if vec is None:
            raise ValueError(f"model has vdim={m['vdim']} and needs a vector;"
                             " pass one from suspects.vectors()")
        w, c = _linear(m)
        t = t + np.atleast_2d(np.asarray(vec, float)) @ w[ns:] + c
    return 1 / (1 + np.exp(-t))


def _linear(m):
    """(weights, constant) with the scaler folded in, for the vector block.

    ((v - mean)/scale) @ coef is v @ (coef/scale) - (mean/scale) @ coef, so a
    chunk of vectors is one matvec and never needs a standardised copy of
    itself. That is the whole reason the corpus pass fits in memory: 1.4M x
    1152 float32 is 6.4 GB resident and this touches one chunk at a time.
    """
    w = np.asarray(m["coef"]) / np.asarray(m["scale"])
    return w, -float(np.asarray(m["mean"])[len(m["names"]):] @ w[len(m["names"]):])


def fit(db):
    """(model, held-out AUC) from every answered card's snapshot.

    Only this deck's cards: `/label?q=rejectlike` kept its keeps' stats rows
    and retired its rejects', so pooling it would teach "has features" as
    "kept" (§ 14cl).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cards, y, ids = [], [], []
    for i, v, ok in db.execute(
            "SELECT p.image_id, p.value, v.ok FROM image_probes p"
            " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
            " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%' GROUP BY p.image_id", (ATTR,)):
        ids.append(i)
        cards.append(json.loads(v))
        y.append(int(ok == 0))
    # DERIVED is recomputed from each card's raw rather than read from its z:
    # every card drawn before it existed carries area and alpha_ratio but no
    # opaque_area, and dropping those would throw away the whole history.
    names = sorted(set(cards[0]["z"]) - SKIP - {DERIVED}) + [DERIVED, "cos"]
    need = [n for n in names[:-2]] + ["area", "alpha_ratio"]
    keep = [k for k, c in enumerate(cards) if all(c["raw"].get(n) is not None for n in need)]
    # The vector is fetched by id and never read from the snapshot, because no
    # card ever wrote one. A card whose image and whose `emb_retired` row are
    # both gone drops out rather than being imputed: a zero vector is 1,152
    # columns of "average" on a block the scaler has no median for, and the
    # positive class is exactly the retired images (entry 44).
    vec = vectors(db, [ids[k] for k in keep])
    lost = [k for k in keep if ids[k] not in vec]
    keep = [k for k in keep if ids[k] in vec]
    if lost:
        print(f"  {len(lost)} answered cards have no vector and are dropped")
    X = np.array([[cards[k]["z"][n] for n in names[:-2]] +
                  [float(_opaque(cards[k]["raw"]["area"], cards[k]["raw"]["alpha_ratio"])),
                   cards[k]["cos"]] for k in keep])
    y = np.array(y)[keep]
    # 22 scalars then 1,152 vector components, in that order, and `score` and
    # `_linear` both slice on len(names) to find the seam. Concatenated rather
    # than stacked or ensembled: `emb_iso` and `cos` are already functions of
    # the vector, so a meta-learner over two fitted scores would be fitting
    # that correlation on the rows that decide the answer (§ 14cq).
    V = np.stack([vec[ids[k]] for k in keep])
    X = np.hstack([X, V])
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    auc = cross_val_score(pipe, X, y, scoring="roc_auc",
                          cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    return {**_freeze(pipe.fit(X, y), names), "vdim": int(V.shape[1]),
            "n": len(y), "rejected": int(y.sum()),
            "auc_cv": float(auc)}, float(auc)


def models():
    """Round names in order: v1, v2, ..."""
    return sorted((p.stem for p in MODELS.glob("v*.json")), key=lambda s: int(s[1:]))


def rule(name):
    """RULES[name], or round `name`'s frozen model at its frozen threshold."""
    if name in RULES:
        return RULES[name]
    m = json.loads((MODELS / f"{name}.json").read_text())
    return lambda z, raw, cos, vec=None: score(m, z, cos, vec) >= m["t"]


def score_all(db, m, ids, z, names, cos, mask, chunk=20_000):
    """P(reject) for every row `mask` selects, -1 elsewhere.

    The one place that knows a vector model cannot be scored in a single call
    over the corpus. The scalar half is one matrix for all rows; the vector
    half is a matvec per chunk against `_linear`'s folded weights, so nothing
    bigger than `chunk` x 1152 is ever resident - 1.4M x 1152 float32 would be
    6.4 GB. A row whose vector is missing stays -1 and therefore never fires:
    54 live images of 1,402,272 have no `emb_image` row (§ 14cr).
    """
    s = np.full(len(ids), -1.0)
    rows = np.flatnonzero(mask)
    zz = {n: z[rows, names.index(n)] for n in m["names"][:-1]}
    if not m.get("vdim"):
        s[rows] = score(m, zz, cos[rows])
        return s
    ns = len(m["names"])
    w, c = _linear(m)
    x = np.column_stack([zz[n] for n in m["names"][:-1]] + [cos[rows]])
    t = ((x - m["mean"][:ns]) / m["scale"][:ns]) @ np.asarray(m["coef"][:ns]) + m["b"] + c
    # A range scan, not `vectors()`: 20,000 vectors take 1.07s this way against
    # 23.20s through the `IN (...)` form, and `emb_retired` accounts for 0.01s
    # of that - the whole 21.6x is the query shape, which is the same trap
    # CLAUDE.md already records on these tables at 0.57s against 10.0s (§ 14cr).
    # v18 paid 862 rows/s for its corpus pass, which is 34 minutes a round;
    # re-timed end to end after this, 1,339,512 rows in 124.1s = 10,790 rows/s,
    # so two minutes. The pass rate is below the fetch rate because it also does
    # the matvec and drops what the scan over-reads. `vectors()` keeps the IN
    # form for its own callers, which ask for a few thousand scattered ids
    # rather than most of the table.
    #
    # Chunked by ascending image_id so each range covers about `chunk` rows
    # whatever order `_features` returned; `q` indexes back into `rows` and `t`,
    # so nothing depends on that order. Only `emb_image` is read: `mask` comes
    # from `ok`, which is live images, and a retired one is not among them.
    pos = np.argsort(ids[rows])
    for k in range(0, len(pos), chunk):
        want = {int(ids[rows[q]]): q for q in pos[k:k + chunk]}
        lo, hi = min(want), max(want)
        # Dense in id space, and the cutoff is measured rather than guessed: the
        # range scan reads the whole span at ~100,000 rows/s (109,497 in 1.10s)
        # while the IN form manages ~870 ids/s (20,000 in 22.93s), so the scan
        # wins until the span is ~115x the chunk. 40x keeps that with margin.
        # A first attempt used 4x and gave most of the win away - corpus chunks
        # span 23,000-109,000 ids for 20,000 rows, because the early id range is
        # heavily retired, and all three measured 20.9-23.8x in the scan's
        # favour. The guard is for the scattered caller, where 5,000 random ids
        # span the whole 3.1M table (620x) and the scan loses 39.1s to 7.1s.
        if hi - lo < 40 * len(want):
            got = [(want[i], np.frombuffer(e, np.float32)) for i, e in db.execute(
                "SELECT image_id, embedding FROM emb_image WHERE image_id BETWEEN ? AND ?"
                " ORDER BY image_id", (lo, hi)) if i in want]
        else:
            got = [(want[i], v) for i, v in vectors(db, list(want)).items()]
        if got:
            q = np.array([a for a, _ in got])
            s[rows[q]] = 1 / (1 + np.exp(-(t[q] + np.stack([v for _, v in got]) @ w[ns:])))
        print(f"\r  scored {min(k + chunk, len(pos)):,}/{len(pos):,}", end="", flush=True)
    print()
    return s


def fire_mask(db, name, ids, z, names, raw, cos, ok):
    """Boolean mask over `ids`: where rule `name` fires, inside `ok`.

    `certify` and `_eligible` both asked `rule(name)(...)` straight across the
    corpus, which a vector model cannot answer in one call; without this they
    would each have grown the same chunked branch.

    Not named `fires`: `certify` binds that as a local (`row.keys() |
    gone.keys()`), which makes the name local for the whole body and shadows
    this at the one call site that needs it most.
    """
    if name in RULES:
        return ok & RULES[name](dict(zip(names, z.T)), dict(zip(names, raw.T)), cos)
    m = json.loads((MODELS / f"{name}.json").read_text())
    if not m.get("vdim"):
        return ok & rule(name)(dict(zip(names, z.T)), dict(zip(names, raw.T)), cos)
    return ok & (score_all(db, m, ids, z, names, cos, ok) >= m["t"])


def pending(db):
    """Cards on live images that nobody has answered yet."""
    return db.execute(
        "SELECT count(DISTINCT p.image_id) FROM image_probes p JOIN images i ON i.id = p.image_id"
        " WHERE (p.attr = ?1 OR p.attr LIKE 'certify:%') AND NOT EXISTS"
        "   (SELECT 1 FROM verdicts v WHERE v.image_id = p.image_id AND v.model = ?1)",
        (ATTR,)).fetchone()[0]


def next_round(db):
    """Fit, freeze as the next v<N>, and deal its deck. Returns (name, cards),
    or None when a round is already running or cards are still unanswered -
    so the label page can ask for one every time its deck is empty."""
    MODELS.mkdir(exist_ok=True)
    with open(LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("a round is already being drawn")
            return None
        if n := pending(db):
            print(f"{n} cards still unanswered")
            return None
        done = models()
        first = {s: lo for s, _, _, lo, _ in tally(db)}
        if done and first.get(f"{done[-1]}:top", 0) >= BAR:
            fires, added = certify(db, done[-1], TOP_CARDS, seed=len(done))
            print(f"{done[-1]} passed once; its second look: {added} cards from {fires:,}")

        m, auc = fit(db)
        # One past the highest, not a count: v21 and v22 were renamed `.crashed`
        # after their deals failed, `models()` stopped seeing them, and four
        # rounds in a row came out as `v23` - each overwriting the last one's
        # frozen model (2026-09-12).
        name = f"v{int(done[-1][1:]) + 1 if done else 1}"
        print(f"{name}: fitted on {m['n']} cards ({m['rejected']} rejected), "
              f"held-out AUC {auc:.3f}", flush=True)
        ids, z, names, raw, near, ok = _features(db, freeze(db))
        cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
        s = score_all(db, m, ids, z, names, cos, ok)
        order = np.argsort(-s)
        m.update(t=float(s[order[TOP_FIRE - 1]]), at=time.time())
        # Not anyone already answered: their verdict trained this fit, and an
        # automatic filter would never act on an image a person has judged.
        seen = {i for i, in db.execute("SELECT image_id FROM verdicts WHERE model = ?", (ATTR,))}
        fresh = ok & ~np.isin(ids, list(seen))
        fire = np.flatnonzero(fresh & (s >= m["t"]))
        m["fires"] = len(fire)
        (MODELS / f"{name}.json").write_text(json.dumps(m))
        rng = np.random.default_rng(len(done) + 1)
        strata = [(f"{name}:top", fire, TOP_CARDS)]
        # `:top` first and setdefault keeps it: it is the rule's certification
        # row, so a card the uncertainty draw would also want must not be
        # pulled out of the cohort the two-pass protocol reads.
        fresh_idx = np.flatnonzero(fresh)
        # Not `near`: that name is already the near-duplicate lookup `_features`
        # returned, which `_deal`/`_card` read below (`near[i][0]`/`near[i][1]`);
        # reusing it here clobbered that dict with an index array and crashed
        # v21's deal with an out-of-bounds `near[i]`.
        unsure = fresh_idx[np.argsort(np.abs(s[fresh_idx] - 0.5))]
        strata += [(f"{name}:uncertain", unsure[:UNCERTAIN_POOL], UNCERTAIN_CARDS)]
        strata += _keep_strata(name, s, fresh)
        strata += [(f"{name}:random", fresh_idx, RANDOM_CARDS)]
        picks = _pick(strata, rng)
        added = _insert(db, _deal(db, picks, ids, z, names, raw, near, ATTR, rng, model=name))
        print(f"{name}: threshold {m['t']:.4f}, fires on {len(fire):,} unanswered images; "
              f"{added} cards dealt")
        return name, added


def _pick(strata, rng):
    """{row: (stratum, p)} drawn from [(stratum, pool, cards)]; an earlier
    stratum keeps a row both would take."""
    picks = {}
    for stratum, pool, k in strata:
        k = min(k, len(pool))
        for r in rng.choice(pool, k, replace=False):
            picks.setdefault(int(r), (stratum, k / len(pool)))
    return picks


def _keep_strata(name, s, fresh, keep=KEEP_CARDS, rejectable=REJECTABLE_CARDS):
    """[(stratum, pool, cards)] for `:keep` and `:rejectable` over scores `s`.

    `s >= 0` because `score_all` leaves -1 on a row with no vector, which would
    otherwise sort to the very bottom and be dealt as the surest keep there is.
    """
    scored = np.flatnonzero(fresh & (s >= 0))
    return [(f"{name}:keep", scored[np.argsort(s[scored])[:KEEP_POOL]], keep),
            (f"{name}:rejectable", scored[s[scored] >= 0.5], rejectable)]


def draw_keep(db, keep=300, rejectable=100, seed=0):
    """Deal both keep-side strata now under the latest frozen model, rather
    than waiting for KEEP_CARDS a round to reach a bound: a person asked for
    300 at once (2026-09-12). Labelled `<latest>:keep`, so it pools with them.
    """
    name = models()[-1]
    m = json.loads((MODELS / f"{name}.json").read_text())
    ids, z, names, raw, near, ok = _features(db, freeze(db))
    cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
    s = score_all(db, m, ids, z, names, cos, ok)
    # as draw_uniform: an image already holding a card would be dropped by
    # `_insert` and the draw would land short without saying so
    spent = {i for i, in db.execute(
        "SELECT image_id FROM verdicts WHERE model = ?1"
        " UNION SELECT image_id FROM image_probes WHERE attr = ?1", (ATTR,))}
    fresh = ok & ~np.isin(ids, list(spent))
    rng = np.random.default_rng(seed)
    strata = _keep_strata(name, s, fresh, keep, rejectable)
    added = _insert(db, _deal(db, _pick(strata, rng), ids, z, names, raw, near, ATTR, rng,
                              model=name))
    print(f"{name}: {added} cards dealt - {keep} from the {KEEP_POOL:,} surest keeps,"
          f" {rejectable} from the {len(strata[1][1]):,} it scores >= 0.5")
    return added


def _fires(rule, card, vec=None):
    """Does `rule` fire on one snapshotted card?

    `vec` is the card image's embedding, which the snapshot does not hold and
    a vector-carrying rule requires; `certify` fetches it by id from
    `emb_retired`, the table that outlives the image.
    """
    raw = {k: np.nan if x is None else x for k, x in card["raw"].items()}
    z = card["z"]
    if DERIVED not in z and raw.get("area") is not None:
        # `fit` recomputes DERIVED from raw for the same reason: every card
        # drawn before the feature existed has area and alpha_ratio but no
        # opaque_area, and `certify` re-reads exactly those snapshots to
        # recover the rejects it has since retired. Without this a model whose
        # names include DERIVED raises KeyError there - unattended, in a
        # gpu-job subprocess whose output goes to DEVNULL.
        z = {**z, DERIVED: float(_opaque(raw["area"], raw["alpha_ratio"]))}
    # The vector is passed only when there is one, so a rule written as
    # (z, raw, cos) - every `RULES` entry and every hand-written predicate -
    # keeps working untouched. A vector-carrying rule handed no vector still
    # fails loudly rather than scoring on a short row: `score` raises when
    # `vdim` is set and `vec` is None.
    args = (z, raw, card["cos"]) + ((vec,) if vec is not None else ())
    return bool(np.all(rule(*args)))


def certify(db, name, n=TOP_CARDS, seed=0):
    """Add up to n cards drawn uniformly from where rule `name` fires.

    Returns (fire set size, cards added). The cohort is its own attr,
    `certify:<name>`, so an image that already holds a deck card joins it
    rather than being dropped by the primary key - pilot band 0 is the top of
    a tail, exactly where a strong rule fires, and dropping those would leave
    a sample that is not uniform over the fire set. Its existing verdict
    counts; nobody is asked twice. But those verdicts are the ones the rule was
    fitted on, concentrated where it fires hardest, so they bias the bound up:
    `tally` reads the cohort twice, and only the `fresh` row - cards with no
    deck answer - is the certification. A second call tops the cohort up from
    the part of the fire set not yet in it.
    """
    attr = f"certify:{name}"
    ids, z, names, raw, near, ok = _features(db, freeze(db))
    cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
    if name.startswith("group:"):
        # "every image from this submission" is a rule like any other, and the
        # cohort is then the unbiased per-group rate the deck's own bands are
        # too small to give (§ 14cm). No predicate: the group is a column.
        key = name[len("group:"):]
        live = np.flatnonzero(ok & np.isin(ids, list(group_ids(db, key))))
        fired = lambda card, vec=None: card.get("group") == key      # noqa: E731
    else:
        pred = rule(name)
        live = np.flatnonzero(fire_mask(db, name, ids, z, names, raw, cos, ok))
        fired = lambda card, vec=None: _fires(pred, card, vec)       # noqa: E731
    row = {int(ids[r]): r for r in live}
    # An image this deck retired has left `stats`, but its snapshot still says
    # whether the rule fires on it; without these the fire set would lose
    # exactly the rejects the deck found.
    # ponytail: images retired by anything else since the freeze (an /outliers
    # reject, a proved copy) are not recovered, so certify soon after a rule is
    # written rather than weeks later.
    # Fetched before the filter, not inside it: a vector rule needs each
    # retired card's embedding to say whether it fires, and `emb_retired` is
    # the only table that still has it.
    left = db.execute(
        "SELECT image_id, value FROM image_probes WHERE (attr = ? OR attr LIKE 'certify:%')"
        " AND image_id NOT IN (SELECT id FROM images)", (ATTR,)).fetchall()
    gv = vectors(db, [i for i, _ in left])
    gone = {i: v for i, v in left if fired(json.loads(v), gv.get(i))}
    fires = row.keys() | gone.keys()
    have = {i for i, in db.execute("SELECT image_id FROM image_probes WHERE attr = ?", (attr,))}
    now = time.time()
    rows = []
    for k, i in enumerate(np.random.default_rng(seed).permutation(sorted(fires - have))[:n]):
        i = int(i)
        v = (_card(db, ids, row[i], z, names, raw, near, fires=len(fires))[1]
             if i in row else gone[i])
        rows.append((i, attr, v, float(k), "siglip2", now))
    db.executemany("INSERT INTO image_probes VALUES (?,?,?,?,?,?)", rows)
    db.commit()
    return len(fires), len(rows)


def tally(db):
    """(label, answered, rejected, lo, hi) with the exact two-sided interval,
    per pilot axis:side, per round band and per certify cohort.

    Only a `v<N>:top` row or a `certify:` fresh row is a rule's precision; a
    pilot row is a depth-band read (see the module docstring).
    """
    from scipy.stats import binomtest

    by = {}
    for a, s, ok, piloted in db.execute(
            "SELECT p.attr, json_extract(p.value, '$.stratum'), v.ok, EXISTS (SELECT 1"
            "   FROM image_probes q WHERE q.image_id = p.image_id AND q.attr = ?1)"
            " FROM image_probes p"
            " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
            " WHERE p.attr = ?1 OR p.attr LIKE 'certify:%'", (ATTR,)):
        if a == ATTR:
            # A rank bin pools across rounds: v9:rank:1000 and v10:rank:1000 are
            # the same question, and kept apart each bin restarts at n=40 every
            # round and none of them ever reaches a bound worth retiring on.
            # `:uncertain` pools the same way from 2026-09-12: "cards near the
            # live boundary" is one evolving question, not a new one each round.
            # `:keep` and `:rejectable` pool too: a 300-card bound on the keep
            # tail is reached across rounds, never inside one.
            # Every other stratum stays per-round - a `v<N>:top` row *is* one
            # rule's precision and pooling those would average two rules.
            if ":rank:" in s:
                key = f"rank:{s.split(':')[2]}"
            elif s.endswith((":uncertain", ":keep", ":rejectable")):
                key = s.split(":")[-1]
            else:
                key = ":".join(s.split(":")[:2])
            by.setdefault(key, []).append(ok)
            continue
        by.setdefault(a, []).append(ok)
        if not piloted:     # see certify: a deck answer helped place the rule
            by.setdefault(f"{a} fresh", []).append(ok)
    out = []
    for s, oks in by.items():
        lo, hi = binomtest(oks.count(0), len(oks)).proportion_ci()
        # the label is read in a table cell, and a group cohort's is a
        # submission url: 32 characters of shared prefix before the one word
        # that differs
        out.append((s.replace("https://opengameart.org/content/", "oga/"),
                    len(oks), oks.count(0), float(lo), float(hi)))
    return sorted(out, key=lambda r: -r[2] / r[1])


def orphans(db):
    """{image_id: file to embed} for every labelled card whose image is gone.

    Entry 44(2). The card's snapshot already names its file - `_card` writes
    `path` for exactly this reason, and the module docstring says so - which
    makes this a join by name. § 14co priced a six-field fingerprint at 70.5%
    with one wrong match in 515 having missed that field; it is not needed and
    is not used. 4,742 of 4,829 orphans resolve, and the number that decides
    entry 45 - the unbiased random stratum - comes back 97 of 98.

    The *cleaned* file when it is still there, not the original.
    `embed.run_images` stores `COALESCE(clean_path, path)`, so every vector in
    `emb_image` is of the derived PNG, and `clean` names that `<id>.png` - the
    id this row is keyed by. A positive class embedded from originals would
    differ from its negatives by the cleaner rather than by what a person
    judged, which is a confound the AUC could not tell from signal. All 4,742
    survive: `retire` deletes rows, never files.
    """
    from .clean import DERIVED as derived

    have = {i for i, in db.execute("SELECT image_id FROM emb_retired")}
    # the attr filter materialised per branch, never as an OR beside a
    # json_extract: the 622k `outline` rows hold non-JSON and SQLite raises
    # `malformed JSON` over the whole query (§ 14co)
    rows = db.execute(
        "SELECT image_id, value FROM image_probes"
        "  WHERE attr = ?1 AND image_id NOT IN (SELECT id FROM images)"
        " UNION ALL"
        " SELECT image_id, value FROM image_probes"
        "  WHERE attr LIKE 'certify:%' AND image_id NOT IN (SELECT id FROM images)",
        (ATTR,))
    want = {}
    for i, v in rows:
        if i in have or i in want:
            continue
        clean = os.path.join(derived, f"{i}.png")
        p = json.loads(v).get("path")
        if os.path.exists(clean):
            want[i] = clean
        elif p and os.path.exists(p):
            want[i] = p
    return want


def recover_vectors(db, batch=32, model_name="siglip2"):
    """Re-embed what `retire` orphaned into `emb_retired`. Returns the count.

    Idempotent and resumable: `orphans` skips anything already recovered and
    the write commits per batch, so an interrupted pass costs one batch. It
    reports every batch because five minutes of silence is indistinguishable
    from a lock wait from outside.
    """
    from . import embed

    want = orphans(db)
    if not want:
        return 0
    by_path = {p: i for i, p in want.items()}
    print(f"recovering {len(want):,} orphaned vectors", flush=True)
    done = 0
    for paths, vecs in embed.image_batches(list(by_path), batch, model_name=model_name):
        db.executemany(
            "INSERT OR REPLACE INTO emb_retired (image_id, embedding, at) VALUES (?,?,?)",
            [(by_path[p], v.astype(np.float32).tobytes(), time.time())
             for p, v in zip(paths, vecs)])
        db.commit()
        done += len(paths)
        print(f"\r  {done:,}/{len(want):,}", end="", flush=True)
    print(f"\r{done:,} vectors recovered into emb_retired"
          f"{f'; {len(want) - done:,} would not decode' if done < len(want) else ''}")
    return done


def _certified(rows, name):
    """Has rule `name` cleared BAR on both of its independent looks?

    The module docstring's two-pass protocol, as a pure function over `tally`
    rows so the gate is testable without a store. Both looks are named exactly
    as `tally` builds them - note the space in `certify:<name> fresh`, and that
    the cohort's *other* row is biased upward by the deck answers that placed
    the rule, so it is deliberately not the key read here. Both `.get` default
    to 0: a misspelled rule, or a cohort nobody ever drew, fails closed rather
    than reading as certified.
    """
    lo = {s: v for s, _, _, v, _ in rows}
    return (lo.get(f"{name}:top", 0.0) >= BAR and
            lo.get(f"certify:{name} fresh", 0.0) >= BAR)


def _eligible(db, name):
    """(ids, judged, late) - the live images rule `name` may retire.

    Three exclusions, each of which can only ever shrink the set:
      - anyone a person has answered. That covers `notpix` for free: the third
        answer is a *keep* that writes its category as a second verdict, so the
        filter which spares a keep spares it, and no separate case is needed.
      - anything ingested after the model froze. The two bounds are about the
        fire set as it stood at `at`; an image added since was never in the
        population they are statements about.
      - `_features`' own `ok`, the population every rule here is defined on,
        which the deck and `certify` already share.
    """
    m = json.loads((MODELS / f"{name}.json").read_text())
    ids, z, names, raw, near, ok = _features(db, freeze(db))
    cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
    fire = fire_mask(db, name, ids, z, names, raw, cos, ok)
    seen = {i for i, in db.execute("SELECT image_id FROM verdicts WHERE model = ?", (ATTR,))}
    added = dict(db.execute("SELECT id, added_at FROM images"))
    out, judged, late = [], 0, 0
    for i in ids[np.flatnonzero(fire)]:
        i = int(i)
        if i in seen:
            judged += 1
        elif (added.get(i) or 0) > m["at"]:
            late += 1
        else:
            out.append(i)
    return sorted(out), judged, late


def retire_fires(db, name, apply=False):
    """List, then retire, the live images a twice-certified rule fires on.

    Two invocations on purpose, and the list on disk is the reason. The fire
    set moves under you - every answer the deck takes retires part of it, and
    it shrank 3,904 -> 3,642 inside one session - so enumerating again at apply
    time would retire a different set than the one a person read and approved.
    The dry run writes the ids; `--apply` reads that file back and retires
    those, re-checking only that each is still live and still unanswered,
    which can subtract from the approved set but never add to it.

    `reason` is `reject_suspect:<name>`, which no other reason in `rejects`
    shares a prefix with, so `pad restore --reason 'reject_suspect:<name>'` is
    an exact undo of this and nothing else.
    """
    from . import ingest

    if not _certified(tally(db), name):
        raise RuntimeError(
            f"{name} has not cleared {BAR} on both looks ({name}:top and "
            f"certify:{name} fresh); it retires nothing")
    path = MODELS / f"{name}.retire.txt"
    if not apply:
        ids, judged, late = _eligible(db, name)
        path.write_text("\n".join(map(str, ids)) + "\n")
        print(f"{name}: {len(ids):,} images to retire, listed in {path}\n"
              f"  excluded, a person judged it:   {judged:,}\n"
              f"  excluded, ingested post-freeze: {late:,}\n"
              f"re-run with --apply to retire exactly these")
        return len(ids)
    if not path.exists():
        raise RuntimeError(f"no list at {path}; run without --apply first")
    ids = [int(x) for x in path.read_text().split()]
    reason = f"{ATTR}:{name}"
    n = skipped = 0
    for k, i in enumerate(ids):
        row = db.execute("SELECT * FROM images WHERE id = ?", (i,)).fetchone()
        if row is None or db.execute(
                "SELECT 1 FROM verdicts WHERE image_id = ? AND model = ?",
                (i, ATTR)).fetchone():
            skipped += 1
            continue
        ingest.retire(db, row, reason)      # commits per row: see CLAUDE.md
        n += 1
        if k % 200 == 0:
            print(f"\r  retired {n:,}/{len(ids):,}", end="", flush=True)
    print(f"\r{n:,} images retired as '{reason}'"
          f"{f', {skipped:,} skipped (gone or since answered)' if skipped else ''}\n"
          f"undo: pad restore --reason '{reason}'")
    return n

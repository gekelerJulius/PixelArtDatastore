"""Rank a tag verifier without a single human label (TODO entry 25).

Every verifier proposed for the tag problem was going to be argued about
against 184 verdicts over 25 images (docs/measured/tag-verification.md § 14o) - enough to
sanity-check one, not enough to rank several. The negative control replaces
them: score the tag an image actually carries, and a tag stolen from another
image, and take the AUC over the two populations. The stolen tag is a negative
by construction, so the ranking costs no labelling session at all.

probes/sam3probe.py is this harness applied to one model; here the scorer is an
argument, so SAM3's presence head (0.697), the SigLIP2 cosine (0.68-0.76) and
the free cross-instrument vote sit in one table on the same rows.

Do not read an operating point off it. A 1:1 true:false prior is not the tag
stream's prior - that is what the verdicts `/label?q=tags` collects are for.
"""
import json
import os
import re

import numpy as np

from . import bench

# The four opinions the corpus already holds per image, none of which is
# consulted when a tag is written (TODO entry 24). Independence is the whole
# value: a verifier sharing an encoder with the thing it verifies agrees with
# it for the wrong reason.
INSTRUMENTS = ("florence2", "qwen3-vl", "dataset", "source")


def auc(t, f):
    """P(true scores above false), ties at half; NaN pairs dropped.

    Mann-Whitney rather than a threshold: a scorer that is well-ordered but
    badly scaled is still a usable ensemble feature, and every candidate here
    is on a different scale.
    """
    m = ~(np.isnan(t) | np.isnan(f))
    t, f = t[m], f[m]
    if not len(t):
        return float("nan"), 0
    return float((np.greater.outer(t, f).sum()
                  + .5 * np.equal.outer(t, f).sum()) / (len(t) * len(f))), int(m.sum())


def ci(t, f, n=2000, seed=0):
    """Bootstrap over *pairs*, not over the two populations separately.

    The pairs are what is drawn: both scores come from one image, so resampling
    the populations independently would understate the correlation and widen
    every interval.
    """
    m = ~(np.isnan(t) | np.isnan(f))
    t, f = t[m], f[m]
    if len(t) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    a = [auc(t[i], f[i])[0] for i in rng.integers(len(t), size=(n, len(t)))]
    return tuple(np.percentile(a, [2.5, 97.5]))


def _tag_words(text):
    """One content word per comma-separated tag: `english text` -> `text`.

    The head noun is last in every tag wd-tagger writes, and a tag that reduces
    to filler ('no humans', 'simple background') names nothing to verify.
    """
    return [ws[-1] for t in text.split(",") if (ws := bench.subject_words(t))]


def triples(db, n=200, source="opus", seed=0):
    """[(id, path, true_word, false_word)], the false word stolen from another row.

    `opus` draws the true word from the hand-written subject - the same draw
    probes/sam3probe.py used with the same seed, so a scorer here is directly
    comparable with § 14n's numbers. `tags` draws one tag per image from
    wd-tagger's own output instead: that is the population a verifier will
    actually run on, it is 845,423 rows rather than 866, and "true" there means
    "the tagger wrote it", not "it is correct" - roughly half of a hand-checked
    sample carries at least one wrong tag (entry 12), so the ceiling is lower
    and the negatives are noisier. Both flaws are identical for every scorer
    being ranked, which is all a ranking needs.
    """
    rng = np.random.default_rng(seed)
    if source == "tags":
        # A multiplicative hash over image_id, not `ORDER BY random()`. random()
        # is not seedable, so `seed` documented a reproducibility this branch
        # never had: two runs of `pad verify` ranked their scorers on different
        # pairs, and § 14p's tags column could not be re-derived from its own
        # command. It cost a wrong reading here before it was noticed - a cached
        # score vector was zipped against a fresh draw and produced an AUC of
        # 0.79 out of nothing. The hash is the same uniform draw, is stable
        # across runs and processes, still pushes a predicate rather than
        # sorting 845,423 rows, and `seed` shifts it so a second independent
        # draw is still there for the asking.
        total = db.execute("SELECT count(*) FROM captions WHERE model='wd-tagger'"
                           " AND text<>''").fetchone()[0] or 1
        # 20x the pairs asked for: rows whose tags all reduce to nothing drop
        # out below, and the permutation then cuts to n.
        k = max(1, min(100_000, round(100_000 * min(total, max(int(n) * 20, 2000))
                                      / total)))
        rows = db.execute(
            "SELECT c.image_id, COALESCE(i.clean_path,i.path), c.text FROM captions c"
            " JOIN images i ON i.id=c.image_id WHERE c.model='wd-tagger'"
            " AND c.text<>''"
            f" AND ((c.image_id + {int(seed)}) * 2654435761) % 100000 < {k}"
            " ORDER BY c.image_id").fetchall()
        rows = [(r[0], r[1], ws[rng.integers(len(ws))])
                for r in rows if (ws := _tag_words(r[2]))]
    else:
        ids, paths, labels, _, _ = bench.evalset(db, n=10_000, source=source)
        # one noun per image: the first content word of the hand-written
        # subject. '?' rows (no determinable subject) carry none and drop out.
        rows = [(i, p, ws[0]) for i, p, l in zip(ids, paths, labels)
                if (ws := bench.subject_words(l))]
    rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
    words = [r[2] for r in rows]
    out = []
    for k, (i, p, w) in enumerate(rows):
        j = int(rng.integers(len(words)))
        while words[j] == w:
            j = (j + 1) % len(words)
        out.append((i, p, w, words[j]))
    return out


def _texts(db, ids):
    """{image_id: {instrument: text}} for the four independent opinions."""
    q = ",".join("?" * len(ids))
    out = {i: {} for i in ids}
    for r in db.execute(
            f"SELECT image_id, model, text FROM captions WHERE image_id IN ({q})"
            f" AND model IN ({','.join('?' * len(INSTRUMENTS))})",
            list(ids) + list(INSTRUMENTS)):
        out[r[0]][r[1]] = r[2]
    # not through image_tags: its `source` arm is a json_each over every row in
    # `images`, and the view has no way to push an id predicate into it.
    for r in db.execute(
            "SELECT i.id, group_concat(j.value, ' ') FROM images i,"
            f" json_each(i.meta,'$.tags') j WHERE i.id IN ({q}) GROUP BY i.id", ids):
        out[r[0]]["source"] = r[1]
    return out


def _hit(text, word):
    return bench.subject_hit(text, word)


def agree(db, rows, only=None):
    """Entry 24: how many independent instruments mention this word.

    `bench.agreement`'s trick asked per tag instead of per caption - and that
    is the strongest trust signal measured in this repo (qwen3-vl is right
    0.544 when florence2 corroborates and 0.226 when it does not, § 2e). Pure
    SQL and string matching over rows already stored: no model, no card.
    """
    txt = _texts(db, [r[0] for r in rows])
    want = [only] if only else INSTRUMENTS
    def score(i, w):
        t = txt.get(i, {})
        got = [t[m] for m in want if t.get(m)]
        # NaN, not 0: an instrument with no caption for this image has said
        # nothing, and scoring that as "does not corroborate" is the mistake
        # § 14p names - it puts silence and disagreement in the same bin.
        return float(sum(_hit(x, w) for x in got)) if got else float("nan")
    return (np.array([score(i, w) for i, _, w, _ in rows]),
            np.array([score(i, f) for i, _, _, f in rows]))


def family(db, rows):
    """Entry 27: do this image's recolour siblings carry the tag too?

    Free structure - `variants.group` has already proved which images are the
    same artwork in another palette - and the sibling's own wd-tagger row is
    an opinion nobody consulted. The image itself is excluded from its family
    or the true tag would score 1.0 by construction.

    Not independent of the tagger, which is the whole caveat: a recolour is
    near-identical input, so a tag wrong on one member is likely wrong on its
    sibling too, and this measures the tagger's consistency as much as the
    tag's truth. NaN where the image has no family or no sibling has a row.
    """
    ids = [r[0] for r in rows]
    q = ",".join("?" * len(ids))
    fam = dict(db.execute("SELECT id, variant_id FROM images"
                          f" WHERE id IN ({q}) AND variant_id IS NOT NULL", ids))
    sib = {}
    if fam:
        # one scan of `images` for the whole batch: variant_id has no index
        # (db.py records why an index is not the automatic answer), so a
        # per-image lookup would be a 694k-row scan apiece.
        g = ",".join("?" * len(set(fam.values())))
        for v, i, t in db.execute(
                f"SELECT i.variant_id, i.id, c.text FROM images i JOIN captions c"
                f" ON c.image_id=i.id AND c.model='wd-tagger'"
                f" WHERE i.variant_id IN ({g})", sorted(set(fam.values()))):
            sib.setdefault(v, []).append((i, t))
    def score(i, w):
        others = [t for j, t in sib.get(fam.get(i), []) if j != i]
        return float(np.mean([_hit(t, w) for t in others])) if others else float("nan")
    return (np.array([score(i, w) for i, _, w, _ in rows]),
            np.array([score(i, f) for i, _, _, f in rows]))


def neighbour(db, rows, k=None, device=None):
    """Entry 26: do the k nearest images carry this tag too?

    The only source in this file that is independent of both the tagger and the
    text tower: SigLIP2 places an image correctly even where no captioner
    describes it (neighbors.py opens on the case), so the neighbours' own
    wd-tagger rows are an opinion about this image that nothing here has asked
    for. Model-free and no card - the vectors are already stored, and
    `neighbors.matrix` runs the matmul wherever PAD_DEVICE points.

    A plain fraction of the k neighbours, not weighted by cosine: `freq` is
    already the ensemble's control for a tag nobody carries, and a weight would
    be a second free parameter fitted on the same 1,000 pairs.

    NaN where the image has no vector or no neighbour has a tagger row - a
    silent instrument is not a zero (see `decided`).
    """
    from . import neighbors
    ids = [r[0] for r in rows]
    near = neighbors.topk(db, ids, k or neighbors.K, device=device)
    tags, nb = {}, sorted({n for ns in near.values() for n, _ in ns})
    for s in range(0, len(nb), 900):          # sqlite's variable limit
        part = nb[s:s + 900]
        tags.update(db.execute(
            "SELECT image_id, text FROM captions WHERE model='wd-tagger'"
            f" AND text<>'' AND image_id IN ({','.join('?' * len(part))})", part))
    def score(i, w):
        t = [tags[n] for n, _ in near.get(i, ()) if n in tags]
        return float(np.mean([_hit(x, w) for x in t])) if t else float("nan")
    return (np.array([score(i, w) for i, _, w, _ in rows]),
            np.array([score(i, f) for i, _, _, f in rows]))


def cosine(db, rows, tower=None):
    """The incumbent: cos(emb_image, text_tower(word)) - what `align` scores with.

    Reads the stored vectors, so every number this scorer produced before
    2026-09-05 19:12 is a floor: 37.5% of `emb_image` came from a different
    encoder until entry 22's re-embed (§ 14l, § 14y). § 14p and § 14x's cosine
    column, and the ensemble fitted over it, are all on the old table.

    `tower` names the text side. The default is align's (`pixel`, our
    fine-tune); `siglip2` is the control that matters, because the fine-tune
    was trained on captions of images this set draws from and would score its
    own training data otherwise.
    """
    from . import align, embed
    tower = tower or align.MODEL
    ids = [r[0] for r in rows]
    q = ",".join("?" * len(ids))
    img = {r[0]: np.frombuffer(r[1], np.float32) for r in db.execute(
        f"SELECT image_id, embedding FROM emb_image WHERE image_id IN ({q})", ids)}
    uniq = sorted({w for r in rows for w in r[2:4]})
    vec = dict(zip(uniq, embed.query_text(uniq, tower)))
    def score(i, w):
        return float(img[i] @ vec[w]) if i in img else float("nan")
    return (np.array([score(i, w) for i, _, w, _ in rows]),
            np.array([score(i, f) for i, _, _, f in rows]))


def replay(db, rows, probe, field="presence"):
    """A model scored once by a probe, read back from its json rather than re-run.

    A grounding model is seconds an image and nothing else in the pipeline
    loads one, so the probe writes `{"rows": [{id, true, false, t_<field>,
    f_<field>}]}` and every ranking after that is free. The draw has to be the
    same one: `opus` at seed 0 is what probes/*probe.py use, and a pair the
    probe never saw comes back NaN, which auc() drops.
    """
    p = os.path.join(os.path.dirname(__file__), "..", "probes", probe)
    by = {(x["id"], x["true"]): x for x in json.load(open(p))["rows"]}
    def score(i, w, f):
        x = by.get((i, w))
        return (float("nan"), float("nan")) if not x or x["false"] != f else \
            (x["t_" + field], x["f_" + field])
    s = [score(i, w, f) for i, _, w, f in rows]
    return np.array([x[0] for x in s]), np.array([x[1] for x in s])


def sam3(db, rows, path=None):
    """§ 14n's presence head. 21.4s an image on the E-cores, hence the replay."""
    return replay(db, rows, path or "sam3probe.json")


SCORERS = {"agree": agree, "cosine": cosine, "sam3": sam3, "family": family,
           "neighbour": neighbour,
           # LocateAnything-3B, written by probes/locateprobe.py. Same
           # instrument class as SAM3 (a VLM emitting <box>), so it gets SAM3's
           # gate on SAM3's rows: `presence` is its own answer to "is it there
           # at all", `area` the box as a fraction of the image - the half
           # § 14n killed.
           "locate": lambda db, rows: replay(db, rows, "locateprobe.json"),
           "locate:area": lambda db, rows: replay(db, rows, "locateprobe.json", "area"),
           "cosine:siglip2": lambda db, rows: cosine(db, rows, "siglip2"),
           **{"agree:" + m: (lambda db, rows, m=m: agree(db, rows, only=m))
              for m in INSTRUMENTS}}


def decided(t, f):
    """(fraction of pairs the scorer separates at all, accuracy on those).

    AUC alone reads a scorer that is silent on most rows as a scorer that is
    wrong on them: a count of agreeing instruments is 0 against 0 whenever the
    instrument has no caption for that image, and every such tie lands at 0.5.
    `agree:qwen3-vl` scored 0.5075 on the wd-tagger draw purely because
    qwen3-vl has captioned 290,698 of 845,414 images. Coverage and correctness
    are different problems and an ensemble treats them differently.
    """
    m = ~(np.isnan(t) | np.isnan(f))
    t, f = t[m], f[m]
    d = t != f
    if not d.sum():
        return 0.0, float("nan")
    return float(d.mean()), float((t[d] > f[d]).mean())


def rank(db, names, n=200, source="opus", seed=0):
    """Yield (name, auc, lo, hi, n_pairs, decided, accuracy) per scorer."""
    rows = triples(db, n, source, seed)
    for name in names:
        t, f = SCORERS[name](db, rows)
        a, k = auc(t, f)
        lo, hi = ci(t, f)
        yield (name, a, lo, hi, k) + decided(t, f)


def freq(db, rows, sample=50_000):
    """How common is this tag in the corpus? The cheapest prior there is.

    A booru tagger's rare labels are its speculative ones - `lapras` on a frog
    sprite - and the frequency needs no model and no card. Estimated from a
    random `sample` of wd-tagger rows rather than all 845,423: a frequency
    prior does not change rank on its third significant figure, and the full
    scan is 20x the wall time for it.

    Returned as log frequency, high = common, so it points the same way as
    every other scorer here.
    """
    n = {}
    for (t,) in db.execute(
            "SELECT text FROM captions WHERE model='wd-tagger' AND text<>''"
            f" ORDER BY random() LIMIT {int(sample)}"):
        for w in set(_tag_words(t)):
            n[w] = n.get(w, 0) + 1
    def score(w):
        return float(np.log1p(n.get(w, 0)))
    return (np.array([score(w) for _, _, w, _ in rows]),
            np.array([score(f) for _, _, _, f in rows]))


SCORERS["freq"] = freq

# The ensemble's terms. `freq` is last because it is the one feature that
# cannot be right on its own - it is a prior over tags, not over (image, tag).
FEATURES = ("cosine", "family", "neighbour", "agree:florence2",
            "agree:qwen3-vl", "agree:dataset", "freq")


def design(db, rows, names=FEATURES):
    """(X, y, groups, columns) - one row per (image, tag), true and false stacked.

    Every feature contributes two columns: its value, and whether it spoke at
    all. Silence is not a low score, and folding a NaN into a floor misranks
    every row the instrument never saw (docs/measured/tag-verification.md § 14p).
    """
    X, cols = [], []
    for name in names:
        t, f = SCORERS[name](db, rows)
        x = np.concatenate([t, f])
        X += [np.nan_to_num(x, nan=0.0), (~np.isnan(x)).astype(float)]
        cols += [name, name + "?"]
    X = np.column_stack(X)
    y = np.r_[np.ones(len(rows)), np.zeros(len(rows))]
    ids = np.array([r[0] for r in rows])
    # grouped by image: the true and false score of one image share everything
    # except the word, so splitting them across folds leaks.
    return X, y, np.r_[ids, ids], cols


def ensemble(db, rows, names=FEATURES, folds=5):
    """Out-of-fold AUC of a logistic regression over `names`, and its weights.

    Out-of-fold and grouped by image, because the alternative flatters itself:
    twelve columns on 2,000 rows will fit the draw.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fit = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    X, y, g, cols = design(db, rows, names)
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, g):
        p[te] = fit().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    w = fit().fit(X, y)[-1].coef_[0]
    return (auc(p[y == 1], p[y == 0])[0], ci(p[y == 1], p[y == 0]),
            sorted(zip(cols, w), key=lambda c: -abs(c[1])))

"""The reject_suspects deck: which images a rule may one day retire without asking.

Entry 35 measured one ranking at its top (§ 14ck). This calibrates rules - a
cutoff per outlier axis, a cutoff on cosine to the nearest manual reject, and a
logistic over all of them - against a person's keep/reject, to an exact 95%
lower bound on precision of 0.95. Nothing here retires anything by rule.

Two phases, because one draw cannot do both jobs. The pilot spreads cards over
depth bands of each tail to find where precision falls off; its strata are not
the images a cutoff would take, so a binomial interval over them is not that
cutoff's precision. `certify` then draws a uniform sample from exactly the set
a proposed rule fires on, and that sample is what the bound is read from. At
lb >= 0.95 that is 59 cards for a rule with no misses and ~92 for one with two,
so a 1,000-card budget certifies a handful of rules, not every axis.

Two things are snapshotted rather than read later, both because `ingest.retire`
deletes them: the image's `stats` row and its vector. A card's features are
written into its `image_probes` row when it is drawn - the table `retire`
leaves alone, as `notpix.like_rejects` already relies on.
"""
import json
import time

import numpy as np

from . import db as dbmod
from . import outliers

ATTR = MODEL = "reject_suspect"     # image_probes.attr and verdicts.model
REFS = dbmod.STORE / "suspect_refs.npz"

# Cards per (side, depth band), from a person's walk of the /outliers views on
# 2026-09-11: "many" rejects on dom_share, "a lot" on brightness and luma_range,
# "some" on the 2s, "a few" on the 1s. contrast and area yielded none and get no
# cards; their z is still snapshotted, as a control for the logistic.
WEIGHT = {"dom_share": 4, "brightness": 3, "luma_range": 3, "sat_std": 2,
          "cast_rg": 2, "hue_conc": 2, "edge_density": 2, "aspect": 2,
          "n_colors": 2, "emb_iso": 2, "colorfulness": 1, "noise": 1}
COS_CARDS = 8       # per depth band of cosine to the nearest frozen reject
RANDOM_CARDS = 20   # uniform over the corpus: what the logistic is calibrated on
# Rank bands inside a tail, log-spaced. The directions are not assumed: both
# sides are drawn, because the rejects that would have said which side were
# retired with their stats rows.
BANDS = (0, 300, 3000, 30000)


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


def nearest(db, refs, chunk=50_000):
    """{image_id: (cosine, path of the nearest frozen reject)}, corpus-wide."""
    import torch

    from .dupes import vectors

    paths, _, rv = refs
    ids, v = vectors(db)                     # honours PAD_DEVICE
    q = torch.from_numpy(rv).to(v.device, v.dtype)
    out = {}
    for i in range(0, len(ids), chunk):
        m = (v[i:i + chunk] @ q.T).max(1)
        for j, c, n in zip(ids[i:i + chunk], m.values.float().cpu().numpy(),
                           m.indices.cpu().numpy()):
            out[int(j)] = (float(c), paths[n])
    return out


def _bands(order, cards, rng):
    """(band index, drawn positions, inclusion probability) per rank band."""
    for b, (lo, hi) in enumerate(zip(BANDS, BANDS[1:])):
        cell = order[lo:hi]
        if len(cell):
            k = min(cards, len(cell))
            yield b, rng.choice(cell, k, replace=False), k / len(cell)


def draw(db, seed=0):
    """Write the pilot deck. Returns how many cards were added.

    Additive: an image already holding a card keeps it, so a second draw (or a
    `certify` later) never re-asks or overwrites an answered snapshot.

    Only images with an `emb_image` vector are drawn - the cosine needs one -
    so every rule this calibrates is defined over embedded images, and a
    certify draw has to sample from that same population.
    """
    refs = freeze(db)
    iso = db.execute("SELECT avg(emb_iso IS NOT NULL) FROM stats").fetchone()[0] or 0
    if WEIGHT.get("emb_iso") and iso < 0.9:
        # a tail over the filled slice is a tail of that slice: _robust fits
        # the median and scale on whatever is not NaN
        raise RuntimeError(f"emb_iso is filled on {iso:.1%} of stats rows; run "
                           "`pad outliers --iso` first")
    ids, _, z, names, raw = outliers.scores(db)
    near = nearest(db, refs)
    sha = dict(db.execute("SELECT id, sha256 FROM images"))
    # a byte copy of a frozen reject is already a policy (ingest.retire_copies),
    # and 40 of entry 35's top 100 were exactly that: a rule certified on them
    # would be measuring the policy
    ok = np.array([sha.get(int(i)) not in refs[1] and int(i) in near for i in ids])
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
    now = time.time()
    order = rng.permutation(len(picks))       # shuffled: a run of one axis trains the eye
    rows = [(int(ids[r]), ATTR, json.dumps({
                "stratum": s, "p": p, "cos": near[int(ids[r])][0],
                "near": near[int(ids[r])][1],
                "z": dict(zip(names, map(float, z[r]))),
                "raw": {n: (None if np.isnan(x) else float(x)) for n, x in zip(names, raw[r])}}),
             float(k), "siglip2", now)
            for k, (r, (s, p)) in zip(order, picks.items())]
    before = db.total_changes
    db.executemany("INSERT OR IGNORE INTO image_probes VALUES (?,?,?,?,?,?)", rows)
    db.commit()
    return db.total_changes - before


def tally(db):
    """Per axis:side, (label, answered, rejected, lo, hi) with the exact interval.

    A pilot read, not a certification: the strata are depth bands, not a
    rule's fire set (see the module docstring).
    """
    from scipy.stats import binomtest

    by = {}
    for s, ok in db.execute(
            "SELECT json_extract(p.value, '$.stratum'), v.ok FROM image_probes p"
            " JOIN verdicts v ON v.image_id = p.image_id AND v.model = ?1"
            " WHERE p.attr = ?1", (ATTR,)):
        by.setdefault(":".join(s.split(":")[:2]), []).append(ok)
    out = []
    for s, oks in by.items():
        lo, hi = binomtest(oks.count(0), len(oks)).proportion_ci()
        out.append((s, len(oks), oks.count(0), float(lo), float(hi)))
    return sorted(out, key=lambda r: -r[2] / r[1])

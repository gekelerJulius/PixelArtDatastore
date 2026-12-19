"""The answer log: every human answer, in the order it was given (TODO entry 100).

`verdicts`, `image_facts` (source 'human'), `images.human_medium` and
`pair_verdicts` each hold one answer per key, so a second look had to live
under a second name (`reject_suspect:again`) or overwrite the first. Here a key
- (task, image, other image) - holds every answer it was ever given, and the
store row is what they resolve to: `record` appends and re-resolves, `undo`
deletes the newest and re-resolves. A store row is a cache of the log, and
`reconcile` rebuilds it.

A task names its store row: `v:<model>` a verdict, `f:<attr>` a human fact,
`medium` the `human_medium` column, `pair` a `pair_verdicts` row (`other_id` is
`b_id`).

**Resolution** (owner, 2026-09-27): answer i of n weighs 1 + (i-1)/(n-1), so
the newest counts twice the oldest. The label is the heaviest value - two
answers always resolve to the newer one - and a head that takes a weight reads
the vote share instead (`soft`). Entry 47 averaged two looks to 0.5 on purpose;
the owner replaced that with this weighting, and with a re-ask that *acts*: a
flip retires or restores exactly as a fresh card would (`effect`).
"""
from collections import Counter
import datetime
import os
import re

from . import pg, util
from .db import utcnow

# How old a key's newest answer must be before it can be asked again. A card
# seen minutes ago is recalled, not re-judged, and the flip rate is then a
# memory test: entry 47's first re-asks were a week or more after the first look.
AGE = datetime.timedelta(days=7)
# The share of every deck that is a blind re-ask (owner, 2026-09-27).
SHARE = 0.05

# What an answer does to the image, per task: which values retire it and which
# keep it. A task not here labels without acting - `v:is_pixel_art` rides beside
# `medium` and the medium task is what acts. `notpix` on a pref card retires
# like a 1: off the scale is still a reject (owner, 2026-09-28), and as a
# neutral answer a 2 -> notpix flip left the image live. A `borderline` medium
# retires too (owner, 2026-09-28): the band is kept as a label, not as corpus.
RETIRE = {"v:reject_suspect": {"false"}, "v:reject_like": {"false"},
          "v:reject_suspect:holdout": {"false"}, "f:pref": {"1", "notpix"},
          "medium": {"not pixel art", "borderline"}}
KEEP = {"v:reject_suspect": {"true"}, "v:reject_like": {"true"},
        "v:reject_suspect:holdout": {"true"}, "f:pref": {"2", "3", "4", "5"},
        "medium": {"pixel art", "true pixel art"}}
# Which retirements a keep undoes: the judgement reasons, never a deterministic
# one - a proved `duplicate` or an `unreadable` file is not wrong because a
# person liked the drawing. The medium question overrides only the medium rule:
# "this is pixel art" says nothing about whether it is good pixel art, which
# is what the gate and the suspects rules retire on. `manual_review` is a
# person's own reject, so only a flip of the same task undoes it (`effect`).
JUDGEMENT = ("reject_gate", "reject_suspect", "medium", "generated", "snow")
# A `bulk:<name>` deck is one verdict written over a whole set by name (the SD
# Gundam rip, 2026-09-29: 222 cards read, ~113k scored 3 unseen). It acts on the
# corpus like any answer but is not a training row: at weight 1 it was 70% of
# the rows and cut the gate's 1s retired from 90.8% to 70.6% on everything else
# (probes/gate_bulk.py). A pref reader that trains ANDs this onto image_facts.
NOT_BULK = ("image_id NOT IN (SELECT image_id FROM answers WHERE task = 'f:pref'"
            " AND deck LIKE 'bulk:%' EXCEPT SELECT image_id FROM answers"
            " WHERE task = 'f:pref' AND coalesce(deck, '') NOT LIKE 'bulk:%')")
OVERRIDE = {"medium": ("medium",)}


def _fold(task):
    """How `flips` compares a task's answers. The medium card went from nine
    kinds to pixel / not / borderline on 2026-09-21, so "3d render" then "not
    pixel art" is one answer given twice: compared raw, 225 of 264 re-asks read
    as flips where 128 were (2026-09-29)."""
    if task == "medium":
        from .medium import fold
        return fold
    return lambda v: v


def weights(n):
    """Answer i of n weighs 1 + (i-1)/(n-1): newest twice the oldest."""
    return [1.0] if n == 1 else [1 + i / (n - 1) for i in range(n)]


def share(values):
    """{value: weighted vote share} over answers given oldest first."""
    got = Counter()
    for v, w in zip(values, weights(len(values))):
        got[v] += w
    total = sum(got.values())
    return {v: w / total for v, w in got.items()}


def resolve(values):
    """The label `values` (oldest first) resolve to, or None for none. A tie
    goes to the value answered most recently."""
    if not values:
        return None
    s = share(values)
    top = max(s.values())
    return next(v for v in reversed(values) if s[v] == top)


def side(task, value):
    return ("retire" if value in RETIRE.get(task, ()) else
            "keep" if value in KEEP.get(task, ()) else None)


def effect(task, before, after):
    """What a change of resolved label does: 'retire', 'restore', 'restore
    manual' (a person's own reject may be undone too) or None.

    Only a change acts. A second answer that agrees does nothing, which is what
    stops a re-ask of a kept image re-restoring it every time; a first answer
    acts as a fresh card always has.
    """
    b, a = side(task, before), side(task, after)
    if before is not None and a == b:
        return None
    if a == "retire":
        return "retire"
    if a == "keep":
        return "restore manual" if b == "retire" else "restore"
    if b == "retire":           # the reject was undone, or became a neutral answer
        return "restore manual"
    return None


# --------------------------------------------------------------- the store

def _key(task, i, other):
    return ("SELECT value FROM answers WHERE task = ? AND image_id = ?"
            " AND other_id IS NOT DISTINCT FROM ?::bigint ORDER BY at, id", (task, i, other))


def values(db, task, i, other=None):
    return [r[0] for r in db.execute(*_key(task, i, other))]


def _write(db, task, i, other, value, at):
    """Put the resolved `value` in the task's store row; None deletes it."""
    if task.startswith("v:"):
        if value is None:
            db.execute("DELETE FROM verdicts WHERE image_id = ? AND model = ?", (i, task[2:]))
        else:
            db.execute("INSERT INTO verdicts (image_id, model, ok, at) VALUES (?, ?, ?, ?)"
                       " ON CONFLICT (image_id, model) DO UPDATE"
                       " SET ok = EXCLUDED.ok, at = EXCLUDED.at",
                       (i, task[2:], value == "true", at))
    elif task.startswith("f:"):
        if value is None:
            db.execute("DELETE FROM image_facts WHERE image_id = ? AND attr = ?"
                       " AND source = 'human'", (i, task[2:]))
        else:
            db.execute(pg.FACT, (i, task[2:], "human", value, None, at))
    elif task == "medium":
        db.execute("UPDATE images SET human_medium = ? WHERE id = ?", (value, i))
    elif task == "pair":
        if value is None:
            db.execute("DELETE FROM pair_verdicts WHERE a_id = ? AND b_id = ?", (i, other))
        else:
            # `auto` is left alone: it is what the detector said, not an answer
            db.execute("INSERT INTO pair_verdicts (a_id, b_id, kind, at) VALUES (?, ?, ?, ?)"
                       " ON CONFLICT (a_id, b_id) DO UPDATE"
                       " SET kind = EXCLUDED.kind, at = EXCLUDED.at", (i, other, value, at))
    elif task == "hand":
        pass    # "same hand?" (entry 109): the log is the store, nothing acts on it
    else:
        raise ValueError(task)


def _resolve_into_store(db, task, i, other):
    rows = db.execute("SELECT value, at FROM answers WHERE task = ? AND image_id = ?"
                      " AND other_id IS NOT DISTINCT FROM ?::bigint ORDER BY at, id",
                      (task, i, other)).fetchall()
    value = resolve([v for v, _ in rows])
    _write(db, task, i, other, value, rows[-1][1] if rows else None)
    return value


def record(db, task, i, value, at, deck=None, other=None):
    """Append one answer and write what the key now resolves to. Returns
    (resolved before, resolved after); the caller commits, then `settle`s."""
    before = resolve(values(db, task, i, other))
    db.execute("INSERT INTO answers (image_id, other_id, task, value, at, deck, reask)"
               " VALUES (?, ?, ?, ?, ?, ?, ?)",
               (i, other, task, str(value), at, deck, before is not None))
    return before, _resolve_into_store(db, task, i, other)


def undo(db, task, i, other=None):
    """Delete the key's newest answer - the owner's choice over a withdrawn
    flag - and re-resolve. Returns (resolved before, resolved after)."""
    before = resolve(values(db, task, i, other))
    db.execute("DELETE FROM answers WHERE id = (SELECT id FROM answers WHERE task = ?"
               " AND image_id = ? AND other_id IS NOT DISTINCT FROM ?::bigint"
               " ORDER BY at DESC, id DESC LIMIT 1)", (task, i, other))
    return before, _resolve_into_store(db, task, i, other)


def settle(db, i, task, before, after):
    """Act on a change of resolved label: retire the image with its family, or
    restore it when what retired it is a reason this task may override.
    Returns (action, ids moved)."""
    from . import ingest
    from .browse_util import HIDDEN, MANUAL
    act = effect(task, before, after)
    row = db.execute("SELECT * FROM images WHERE id = ?", (i,)).fetchone()
    if not act or not row:
        return act, []
    if act == "retire":
        # a retired image stays under the reason it has: re-retiring it as
        # manual_review would lose which rule took it
        ids = ingest.retire_family(db, row, MANUAL) if row["state"] == "live" else []
        HIDDEN.update(ids)
        return act, ids
    ok = OVERRIDE.get(task, JUDGEMENT) + ((MANUAL,) if act == "restore manual" else ())
    if row["state"] == "live" or not (row["reason"] or "").startswith(ok):
        return act, []
    ids = [r for _, r in ingest.restore(db, row["reason"], path=row["path"], copies=True) if r]
    db.commit()
    HIDDEN.difference_update(ids)
    return act, ids


# --------------------------------------------------------------- readers

def soft(db, task):
    """{image_id: {value: weighted share}} for every image `task` has an answer on."""
    return {i: share(v) for i, v in db.execute(
        "SELECT image_id, array_agg(value ORDER BY at, id) FROM answers"
        " WHERE task = ? AND other_id IS NULL GROUP BY image_id", (task,))}


def counts(db):
    """{task: keys answered}; `f:<attr>` read as `<attr>`, what QUEUE's targets name."""
    n = {}
    for t, k in db.execute("SELECT task, count(DISTINCT (image_id, other_id)) FROM answers"
                           " WHERE task LIKE 'f:%' OR task IN ('medium', 'v:reject_suspect')"
                           " GROUP BY 1"):
        n[{"v:reject_suspect": "reject"}.get(t, t[2:] if t.startswith("f:") else t)] = k
    return n


def flips(db):
    """[(task, re-asked keys, flipped, lo, hi, {"a→b": n})]: how often the
    newest answer disagrees with the one before it, with the exact interval.
    The ceiling on every head trained on the task, and the one number a re-ask
    exists to produce. Per-tag tasks pool as `v:tag:*`."""
    got = {}
    for task, vals in db.execute(
            "SELECT task, array_agg(value ORDER BY at, id) FROM answers"
            " GROUP BY task, image_id, other_id HAVING count(*) > 1"):
        g = got.setdefault(re.sub(r"^v:(tagc?|noun):.*", r"v:\1:*", task), Counter())
        g["n"] += 1
        a, b = map(_fold(task), vals[-2:])
        if a != b:
            g["flip"] += 1
            g[f"{a}→{b}"] += 1
    out = []
    for t, g in sorted(got.items()):
        n, k = g.pop("n"), g.pop("flip", 0)
        out.append((t, n, k, *util.ci(k, n), dict(g.most_common(4))))
    return out


def band_flips(db, task):
    """[(band, re-asked, flipped, lo, hi)] over `task`'s dealt cards answered
    since their deal: the audit's yardstick is its flip rate against the
    uniform band's (entry 104.3). Cards dealt before bands were written carry
    the task's name as theirs."""
    f = _fold(task)
    got = {}
    for band, v in db.execute(
            "SELECT p.value, v FROM image_facts p JOIN LATERAL (SELECT array_agg(a.value ORDER BY a.at, a.id) v"
            "       FROM answers a WHERE a.image_id = p.image_id AND a.task = ?) a ON true"
            " WHERE p.attr = ? AND array_length(v, 1) > 1"
            "   AND EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id"
            "               AND a.task = ? AND a.at >= p.at)", (task, f"reask:{task}", task)):
        g = got.setdefault(band, [0, 0])
        g[0] += 1
        g[1] += f(v[-1]) != f(v[-2])
    out = []
    for band, (n, k) in sorted(got.items()):
        out.append((band, n, k, *util.ci(k, n)))
    return out


# --------------------------------------------------------------- re-asks

def _served(path, clean):
    """The file a card shows exists: a purged one would render differently
    from a fresh card, and the look would not be blind."""
    return os.path.exists(clean or path or "")


def _moved(db, task, i, at):
    """The thing a caption or tag verdict judged has been rewritten since, so
    asking again asks a different question."""
    m = task[2:]
    if m.startswith(("tag:", "tagc:")):
        m = "wd-tagger"
    return bool(db.execute("SELECT 1 FROM captions WHERE image_id = ? AND model = ?"
                           " AND created_at > ?", (i, m, at)).fetchone())


def draw(db, tasks, k, skip=(), age=AGE, now=None):
    """Up to `k` (task, image_id) keys to ask again, uniform over the keys of
    `tasks` (LIKE patterns) whose newest answer is older than `age`. Retired
    images are in the pool while the file the card shows still exists."""
    if k <= 0:
        return []
    now = now or utcnow()
    out = []
    for task, i, at, path, clean in db.execute(
            "SELECT a.task, a.image_id, max(a.at), i.path, i.clean_path FROM answers a"
            " JOIN images i ON i.id = a.image_id"
            " WHERE a.task LIKE ANY(?) AND a.other_id IS NULL AND NOT a.image_id = ANY(?)"
            " GROUP BY 1, 2, 4, 5 HAVING max(a.at) < ? ORDER BY random() LIMIT ?",
            (list(tasks), list(skip), now - age, 8 * k)).fetchall():
        if i in {j for _, j in out} or not _served(path, clean):
            continue
        if task.startswith("v:") and task[2:] not in RETIRE and _moved(db, task, i, at):
            continue
        out.append((task, i))
        if len(out) == k:
            break
    return out


def deal(db, task, ids, now=None, band=None, first=False):
    """Deal `ids` as dealt re-ask cards for `task` (`/label?q=again`), in the
    order given. A card is answered when the key has an answer at or after it.
    `band` names why it was dealt, so its flip rate reads apart from the
    uniform one (`band_flips`); `first` puts the cards ahead of every one
    already dealt."""
    now = now or utcnow()
    k0 = 0.0
    if first:
        k0 = (db.execute("SELECT min(conf) FROM image_facts WHERE attr = ?",
                         (f"reask:{task}",)).fetchone()[0] or 0.0) - len(ids)
    db.executemany(pg.FACT, [(i, f"reask:{task}", "deck", band or task, k0 + k, now)
                             for k, i in enumerate(ids)])
    db.commit()
    return len(ids)


def uniform(db, task, n):
    """`n` keys of `task`, uniform over what `draw` may ask."""
    return [i for _, i in draw(db, [task], n)]


def _quality(db):
    """Every medium label's id, least likely right first: cleanlab over the
    latest round's pixel head refit out of fold."""
    import numpy as np
    from cleanlab.rank import get_label_quality_scores
    from sklearn.model_selection import cross_val_predict
    from . import medium, suspects
    lab = medium.labels(db, pref=False)     # the rows `medium.fit` trains on
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec]
    m = medium.load(medium.models()[-1])
    X = medium._x(m, np.stack([vec[i] for i in ids]).astype(np.float32))
    y = np.array([lab[i][0] for i in ids])
    p = cross_val_predict(medium._pix_head().set_params(n_jobs=8), X, y, cv=5,
                          method="predict_proba")
    return [ids[k] for k in np.argsort(get_label_quality_scores(y, p))]


def ranked(db, n):
    """The `n` medium answers cleanlab rates least likely to be right - the
    labels worth a second look first, where a uniform re-ask spends most of its
    cards confirming the easy majority."""
    order = _quality(db)
    # the same eligibility as a uniform re-ask: old enough, file on disk
    ok = {i for _, i in draw(db, ["medium"], len(order), age=AGE)}
    return [i for i in order if i in ok][:n]


# A label the file's own measurements contradict (TODO entry 104.3), dealt
# ahead of `ranked` whether or not the rules lift an AUC (owner, 2026-09-27).
# The thresholds are the entry's words, not fitted to the labels they audit.
# Neither rule is strong on its own - each fires on the opposite label 26% of
# the time (§ 14fc) - which is what the re-ask is for. A NULL column never
# fires: retired rows lack `aa` 16% of the time against 0.4% live, and a rule
# that read the gap would be auditing retirement, not the file (§ 14fa).
AUDIT = {
    1: "NOT i.was_lossy AND i.true_colors > 256 AND i.pixel_scale <= 1",
    0: "i.pixel_scale >= 2 AND i.true_colors <= 12 AND s.aa >= 0 AND s.aa < 0.01",
}


def audit(db):
    """The medium labels an AUDIT rule contradicts - pixel art the file says
    is not, and the reverse - that may be asked again, cleanlab's order."""
    from . import medium
    lab = medium.labels(db)
    hit = set()
    for y, rule in AUDIT.items():
        ids = [i for i, (v, _) in lab.items() if v == y]
        hit |= {r[0] for r in db.execute(
            "SELECT i.id FROM images i LEFT JOIN image_stats s ON s.image_id = i.id"
            f" WHERE i.id = ANY(?) AND {rule}", (ids,))}
    ok = {i for _, i in draw(db, ["medium"], len(lab), age=AGE)}
    return [i for i in _quality(db) if i in hit and i in ok]


def reconcile(db, apply=False):
    """Set every store row to what its key resolves to, and act on the ones
    that change - the historic re-asks included, which entry 47 recorded and
    never acted on. Yields (task, image_id, store, resolved, action, ids)."""
    for task, i, other, vals, store in db.execute("""
            WITH k AS (SELECT task, image_id, other_id,
                              array_agg(value ORDER BY at, id) vals
                         FROM answers GROUP BY 1, 2, 3)
            SELECT k.*, CASE
              WHEN task LIKE 'v:%' THEN (SELECT ok::text FROM verdicts v
                    WHERE v.image_id = k.image_id AND v.model = substr(k.task, 3))
              WHEN task LIKE 'f:%' THEN (SELECT value FROM image_facts f
                    WHERE f.image_id = k.image_id AND f.attr = substr(k.task, 3)
                      AND f.source = 'human')
              WHEN task = 'medium' THEN (SELECT human_medium FROM images
                    WHERE id = k.image_id)
              WHEN task = 'pair' THEN (SELECT kind FROM pair_verdicts p
                    WHERE p.a_id = k.image_id AND p.b_id = k.other_id) END
            FROM k""").fetchall():
        now = resolve(vals)
        if now == store:
            continue
        act, ids = effect(task, store, now), []
        if apply:
            _resolve_into_store(db, task, i, other)
            db.commit()
            act, ids = settle(db, i, task, store, now)
        yield task, i, store, now, act, ids

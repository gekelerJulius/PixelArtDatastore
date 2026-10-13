"""The arrival reject gate: would a person throw this image away.

One LightGBM over everything known about an image - medium's heads, head77, a
logistic head and a pref ridge on people's answers, the file scalars,
`image_stats` and pixilart's metadata - fit and frozen by
`probes/gate_combined.py` (docs/measured/bookkeeping.md § 14es, arrivals AUC
0.901). This module is its replay: `features` and `score` moved here from the
probe so a stage can run them, and the probe imports them back.

The stage writes `images.reject_p` for every embedded, measured row and
retires the ones over their source's cut (CUT, else DEFAULT). v1 (`.gate_combined.pkl`, CUT
0.856) read 0.897 on look one and 0.717 on look two, and a blind re-ask put
the gap in the draws, so it was never armed. v2 is the same fit with both
looks' answers in it (`gate_combined.py --v2`). Look three
(`certify:arrivals:band3`, 90 cards per 5% band of v2's p) read it per source
(TODO entry 96): pixilart's top 20%, p >= 0.861, is 153/164 bad = 0.933 (lb
0.891), and spriters is 0.586 over the same bands and 0.744 even in the top
5%. So v2 was armed on pixilart alone at p >= 0.86.

v4 (`probes/gate_five.py --freeze`) is the same recipe fit on the owner's five
scores (1-5; a reject is 1, an image answered both ways 2) with the spriters
and near-cut decks in it, and is judged per score, not by precision: out of
fold, spriters p >= 0.71 retires 90% / 62% / 13% / 1.6% / 0 of scores 1-5 and
pixilart p >= 0.77 retires 90% / 30% / 13% / 1.5% / 0. The owner took those
cuts 2026-09-23. They are a p and not a share, because the share moves: v1's
cut went from 15% to 20.3% of arrivals in nine hours.

The same day it was armed on the whole corpus at 0.71, pixilart kept at 0.77:
reddit's 1,032 goods and pixeljoint's 450 lose none at 0.71 out of fold
(reddit retires 95% / 82% / 2% of 1-3), and reddit-authors, whose 112 goods
lost 3, was read on its own deck - 200 cards uniform over its p >= 0.71
(`gate_deck.py --authors`) scored 187 / 10 / 3 / 0 / 0. 200 of what it then actually retired (pixilart,
`gate_deck.py --retired`) read 185 rejects / 15 keeps, every keep under p 0.95.

v5 (`probes/gate_five.py --v5 --freeze`, 2026-09-29) is the same recipe again
with the 990 readgate cards and every answer since v4. On the 3,055 scored rows
v4 never saw, at v4's own 1-2 catch, it retires 1.4% of 4s against v4's 3.0%
and 11% of 3s against 16%; on the readgate cards alone, v4's retirements, it
ranks 1-2 over 4-5 at AUC 0.77 where v4 is 0.47. Each cut is the p that loses
1% of that source's 4-5s out of fold (owner, 2026-09-29), sources under ~150
goods at DEFAULT. It judges what arrives from now on: rows v4 scored keep v4's
p, and what v4 retired stays retired (no v5 band of it is <= 10% 1s).

2026-10-12: the three cuts went to 0.55 on the owner's scores of 961 live
rows under them (§ 14if): a pixilart cut there retires rows that are 0.77 1-2,
0.22 3 and 0.016 [0.005, 0.029] 4-5, and under it the 1-2 share falls to 0.63;
spriters is 0/188 4-5 and reddit-authors 3/187. The whole live corpus was
re-scored by v5 for it (`run(ids=)`), because v4's p on the older rows hid
10.0% of live pixilart that v5 already put over 0.773.

2026-10-13: spriters went to 0.40 on the whole deck of 1,400: 0/350 4-5 in any
band and 0/150 under 0.55 (ub 0.024), 1-2 flat at 0.84-0.94. The other two
stay: under 0.55 pixilart is 0.03-0.09 4-5 and reddit-authors 6/150, with its
1-2 share down from 0.87 to 0.73. Nothing is dealt under 0.40.
"""
import datetime
import json
from pathlib import Path

import numpy as np

from . import dupes, pg
from .db import commit_retry, utcnow

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / ".gate_combined_v5.pkl"
HEAD77 = ROOT / ".head77.npz"
# every source at DEFAULT (v5's out-of-fold 1%-of-4-5s cut), and a source's own
# cut where the owner scored the live rows under it (§ 14if, 2026-10-12);
# these three were 0.773 / 0.824 / 0.913 until then, and spriters 0.55 for a day
DEFAULT = 0.718
CUT = {"pixilart": 0.55, "spriters": 0.40, "reddit-authors": 0.55}
ARMED = True
# No date bound any more: the pre-window corpus was measured per source before
# it was armed there (module docstring). The first batch, arrivals since
# 2026-09-09 only, went out as 'reject_gate:v4 spriters p>=0.71 pixilart p>=0.77'.
REASON = f"reject_gate:v5 p>={DEFAULT} " + " ".join(f"{s} p>={c}" for s, c in CUT.items())
# what v4 retired, which gate_read and gate_deck's reads are about
V4_REASON = "reject_gate:v4 p>=0.71 pixilart p>=0.77"
SCALARS = ("width", "height", "native_w", "native_h", "pixel_scale", "n_colors",
           "true_colors", "alpha_ratio", "bytes", "n_frames", "sheet")
STATS = ("brightness", "contrast", "luma_range", "sat_mean", "sat_std", "cast_rg",
         "cast_yb", "colorfulness", "hue_conc", "edge_density", "entropy",
         "dom_share", "noise", "dither", "aa")
# A person's answer outranks the gate: any reject deck, the pixel-art question,
# pref, or a medium label. `retire_family` protects a family's keeps on its own.
ANSWERED = ("(i.human_medium IS NOT NULL"
            " OR EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
            "   AND (v.model LIKE 'reject%' OR v.model IN ('is_pixel_art', 'pref:notpix')))"
            " OR EXISTS (SELECT 1 FROM image_facts f WHERE f.image_id = i.id"
            "   AND f.attr = 'pref'))")
_FROZEN = {}


def frozen():
    if not _FROZEN:
        import joblib
        _FROZEN.update(joblib.load(FROZEN))
    return _FROZEN


def features(db, ids, srcs=None, fmts=None):
    """Feature matrix; `srcs`/`fmts` pin the categorical codes a frozen model
    was fit with, because codes built per batch would renumber them."""
    q = ",".join(f"i.{c}" for c in SCALARS) + "," + ",".join(f"s.{c}" for c in STATS)
    rows = {r[0]: r for r in db.execute(
        f"SELECT i.id, i.source, i.format, i.has_alpha, i.was_lossy, {q}, m.meta"
        " FROM images i LEFT JOIN image_stats s ON s.image_id = i.id"
        " LEFT JOIN image_side m ON m.image_id = i.id WHERE i.id = ANY(?)", (ids,))}
    srcs = srcs or sorted({(r[1] or "").split(":")[0] for r in rows.values()})
    fmts = fmts or sorted({r[2] or "" for r in rows.values()})
    code = lambda xs, x: xs.index(x) if x in xs else np.nan  # noqa: E731
    names = (["source", "format", "has_alpha", "was_lossy"] + list(SCALARS) + list(STATS)
             + ["aspect", "bpp", "likes", "views", "like_rate", "age_d", "desc_len", "tags"])
    out = np.full((len(ids), len(names)), np.nan, np.float32)
    for k, i in enumerate(ids):
        r = rows.get(i)
        if r is None:
            continue
        num = [np.nan if v is None else float(v) for v in r[5:5 + len(SCALARS) + len(STATS)]]
        w, h = num[0], num[1]
        m = r[-1] or {}
        m = json.loads(m) if isinstance(m, str) else m
        likes, views = m.get("score"), m.get("views")
        d = m.get("description") or ""
        age = np.nan
        if isinstance(m.get("created"), str):
            try:
                age = (datetime.datetime(2026, 9, 1) - datetime.datetime.fromisoformat(
                    m["created"]).replace(tzinfo=None)).days
            except ValueError:
                pass
        out[k] = ([code(srcs, (r[1] or "").split(":")[0]), code(fmts, r[2] or ""),
                   float(bool(r[3])), np.nan if r[4] is None else float(r[4])] + num
                  + [max(w, h) / max(min(w, h), 1), (num[8] or 0) / max(w * h, 1),
                     np.nan if likes is None else float(likes),
                     np.nan if views is None else float(views),
                     np.nan if not views else float(likes or 0) / views, age,
                     len(d) if m else np.nan, d.count("#") if m else np.nan])
    return names, out, srcs, fmts


def predict(db, ids, V, fz=None):
    """P(a person throws it away) for `ids` with their vectors `V`."""
    from . import medium
    fz = fz or frozen()
    m = medium.load(fz["medium"])
    p_pix, kinds, notpix = medium.predict(m, V)
    h = np.load(HEAD77)
    head77 = V @ h["coef"][0].astype(np.float32) + float(h["b"][0])
    _, F, _, _ = features(db, ids, fz["srcs"], fz["fmts"])
    Xp = medium._x({"text": np.asarray(m["text"], np.float32)}, V)
    base = np.column_stack([F, p_pix, notpix, kinds, head77,
                            fz["vec"].decision_function(V), fz["pref"].predict(Xp)])
    return fz["gbm"].predict_proba(base)[:, 1]


def score(db, ids, fz=None):
    """{id: p} for scattered ids - the probes' and the decks' entry."""
    from . import suspects
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    if not ids:
        return {}
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    return dict(zip(ids, predict(db, ids, V, fz)))


def run(db, limit=None, chunk=20_000, ids=None):
    """The stage: score pending rows a chunk per commit, and retire the ones
    over CUT once ARMED. Yields (done, total). `ids` re-scores those rows
    instead, which is how a new model or cut reaches rows already stamped."""
    from . import suspects
    # newest first: the gate is for arrivals, and in id order they waited
    # behind 8.7M older rows, weeks of this lane's share (2026-09-23)
    ids = ids if ids is not None else [r[0] for r in db.execute(dupes.first(
        "SELECT id FROM images i", pg.pending("reject"), limit, order="i.id DESC")).fetchall()]
    for k in range(0, len(ids), chunk):
        # the range scan: `suspects.vectors`' IN form is ~870 ids/s, which was
        # the whole of `score`'s 862 rows/s on 20k arrivals (2026-09-23)
        got = suspects.fetch(db, ids[k:k + chunk])
        part = [i for i in ids[k:k + chunk] if i in got]
        now = utcnow()
        p = part and [float(a) for a in predict(
            db, part, np.stack([got[i] for i in part]).astype(np.float32))]
        db.rollback()
        # a pending row with no vector would pend forever and starve the lane
        gone = [i for i in ids[k:k + chunk] if i not in got]
        def write():
            if part:
                # one statement: the 20k-row executemany was 26s of a 39s chunk
                db.execute("UPDATE images i SET reject_p = u.p, reject_at = ?"
                           " FROM unnest(?::bigint[], ?::float8[]) u(id, p) WHERE i.id = u.id",
                           (now, part, p))
            if gone:
                db.execute("UPDATE images SET reject_at=? WHERE id = ANY(?)", (now, gone))
        # retried: a shard of `--rescore` died here on a deadlock with another
        # shard retiring this chunk's family members (2026-10-13)
        commit_retry(db, write)
        if ARMED and part:
            retire(db, part)
        yield min(k + chunk, len(ids)), len(ids)


def over(db, ids=None):
    """Live, unanswered rows whose stored p clears their source's cut."""
    w = "" if ids is None else " AND i.id = ANY(?)"
    a = (list(CUT), list(CUT.values()), DEFAULT)
    return [r[0] for r in db.execute(
        "SELECT i.id FROM images i LEFT JOIN unnest(?::text[], ?::float8[]) c(src, cut)"
        "  ON split_part(i.source, ':', 1) = c.src"
        # reject_at: a p left by an earlier model is re-pended, not current -
        # 2,290 v1/v2 ps cleared these cuts on the day the date bound came off
        f" WHERE i.state = 'live' AND i.reject_at IS NOT NULL AND i.reject_p >= coalesce(c.cut, ?)"
        f" AND NOT {ANSWERED}{w} ORDER BY i.reject_p DESC",
        a if ids is None else a + (list(ids),))]


def retire(db, ids=None, batch=500):
    """Retire what `over` names, byte copies and recolours with it
    (`ingest.retire_family`, as head77's cut). Returns the count retired."""
    from . import ingest
    todo, n = over(db, ids), 0
    def one(ids):
        return sum(len(ingest.retire_family(db, r, REASON, commit=False)) for r in db.execute(
            "SELECT * FROM images WHERE id = ANY(?) AND state = 'live'", (ids,)).fetchall())
    for k in range(0, len(todo), batch):
        # the backlog pass died at 740k/6.17M on a deadlock with the pipeline's lanes
        n += commit_retry(db, lambda b=todo[k:k + batch]: one(b))
        if len(todo) > batch:
            print(f"\r  retired {n:,} from {min(k + batch, len(todo)):,}/{len(todo):,}",
                  end="", flush=True)
    return n


def readgate(db):
    """Move v4's unanswered read cards (`gate_deck.py`'s `gate:v4:<src>:near|high`,
    dealt as keep/reject) to /label?q=readgate as blind pref 1-5 (TODO entry
    96): a binary keep cannot tell the 4-5s the owner's rule restores on from
    the 2-3s it lets go. Answered cards stay where they are."""
    n = db.execute("""
        UPDATE image_facts p SET attr = 'readgate:card', at = now()
         WHERE p.attr = 'reject_suspect:again' AND p.value LIKE '%%gate:v4:%%:%%'
           AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.image_id = p.image_id
                 AND a.task = 'v:reject_suspect' AND a.at >= p.at)""").rowcount
    db.commit()
    return n

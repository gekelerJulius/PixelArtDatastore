"""How much of a caption is not in the image? Every content noun of a caption
(`content_chips.nouns`) is one claim, and § 14fr's judge is asked it with the
image: `noun_judges.Q` to qwen3-vl, P(yes) off the first token. A caption's
"no" share is its invention rate as the judge reads it.

The judge is not the owner. On the owner's 2,743 chips qwen3-vl calls 0.777 of
the absent nouns absent and 0.090 of the present ones (§ 14fr: 298 of 1,334
added, 127 of 1,409 missed), so the corrected column is Rogan-Gladen with those
two rates - on chips dealt from another population, which is why it is a
column and not the headline. And qwen3-vl is judging its own caption on one
arm: a model that wrote "a river" tends to say yes to "a river", so that arm's
rate is a lower bound until a person answers the same chips.

Arms are `merge_ablate`'s and `caption_grounded`'s, on their rows. Answers are
cached per (image, noun), so an interrupted run resumes and a new arm asks
only its new nouns. `deal` puts the same claims in front of the owner and
`owner` reads the table off their answers, which is the only reading of an arm
the judge itself edited (`caption_grounded`'s verify arms).

    ./gpu-job.sh caption-invented env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/caption_invented.py
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/caption_invented.py deal 100   # then /label
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/caption_invented.py owner
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/caption_invented.py filt    # which score finds them
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/caption_invented.py held    # the filter on cards the cut never saw
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/caption_invented.py combine
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from pad import attrs, bench, pg, util
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
import content_vlm as cv  # noqa: E402
from content_chips import CARD, PREFIX, _nlp, nouns  # noqa: E402
from merge_ablate import OUT  # noqa: E402
from noun_judges import Q  # noqa: E402

CACHE = cv.SCRATCH / "caption_invented.json"
GROUNDED = cv.SCRATCH / "caption_grounded.json"
SOURCE = "probe:caption"
# the first is read off the store, the rest off `merge_ablate`'s file
ARMS = ("stored qwen3-vl", "no qwen3-vl", "qwen3-vl + artist", "all sources")
# The arms whose nouns go on the owner's cards; every arm stays in a card's
# `cap`, so `owner` still reads the others on whatever is answered. All 17 were
# 5,363 chips on 200 cards. Dropped on the judge's 1,000 rows, as an ordering
# (it catches 0.41 of the owner's absent nouns here, not § 14fr's 0.777):
# both thinking arms (0.124 against 0.117 and 0.085 against 0.084, at 43
# rows/min for 81), `strict` (0.075 against stored 0.077), `long` and `long
# verify` (their strict twins are lower: 0.117 against 0.132), recheck (0.125),
# `long strict unclear` (0.116 against 0.117), guesses (0.142, the worst
# qwen3-vl arm) and `qwen3-vl + artist` (0.120 at 2.4 nouns, under both its
# neighbours, and 48 whole cards already). Dropped on the owner's first 783
# chips: `long strict` and `long strict verify`, 0.372 and 0.336 absent per
# noun on 21 whole cards against 0.199 for stored, every one with an invention
# (21/21, lower bound 0.84), at 12 nouns a card. `FILTER`'s arms add few chips:
# a filtered caption's nouns are its base's, less the dropped.
DECK = ("stored qwen3-vl", "no qwen3-vl", "all sources", "strict unclear", "merge + image",
        "merge + image verify", "stored qwen3-vl drop", "stored qwen3-vl filter",
        "merge + image drop", "merge + image filter")
# `caption_grounded.py filter` writes these, on the dealt cards only (the cut
# is the owner's, so nothing but their chips can read them): arm -> (the arm
# it edits, the first turn that arm was written under)
FILTERED = cv.SCRATCH / "caption_filtered.json"
FILTER = {"stored qwen3-vl": "", "merge + image": None}
# the share of the owner's present nouns the cut keeps: 0.330 absent -> 0.164
# [0.131, 0.201] on 724 chips, against 0.245 at 0.95 and 0.210 at 0.90
KEEP = 0.8
# § 14fr, qwen3-vl against the owner: P(judge says no | absent), P(no | present)
SENS, FALSE_NO = 1036 / 1334, 127 / 1409


def load(db):
    """(ids, {arm: {id: caption}}, {arm: {id: nouns}}, paths, gated scene ids,
    gated ids) on `merge_ablate`'s rows; `caption_grounded`'s arms join the
    four once its file exists."""
    ids, _, _, _, _ = bench.evalset(db, 1000, source="corpus")
    ids = list(ids)
    done = json.load(open(OUT))
    text = {a: dict(zip(ids, done[a])) for a in ARMS[1:]}
    text[ARMS[0]] = dict(db.execute(
        "SELECT image_id, text FROM captions WHERE model = 'qwen3-vl' AND image_id = ANY(?)", (ids,)))
    if GROUNDED.exists():
        text.update({a: dict(zip(ids, v)) for a, v in json.load(open(GROUNDED)).items()})
    if FILTERED.exists():
        text.update({a: dict(zip(ids, v)) for a, v in json.load(open(FILTERED)).items()})
    paths = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images WHERE id = ANY(?)", (ids,)))
    gated = {r[0] for r in db.execute(
        f"SELECT i.id FROM images i WHERE i.id = ANY(?) AND {pg.LIVE} AND {pg.gate_sql()}", (ids,))}
    scene = {r[0] for r in db.execute(
        "SELECT image_id FROM image_facts WHERE attr = 'bg:scene' AND source = 'head'"
        " AND conf >= 0.5 AND image_id = ANY(?)", (ids,))} & gated
    db.rollback()
    nlp = _nlp()
    said = {a: dict(zip(ids, nouns([text[a].get(i) for i in ids], nlp))) for a in text}
    return ids, text, said, paths, scene, gated


def main():
    db = dbmod.connect()
    ids, text, said, paths, scene, _ = load(db)
    # the filter's arms are on the dealt cards only, and cut by this judge
    ARMS = tuple(a for a in text if not a.endswith((" drop", " filter")))
    yes = json.load(open(CACHE)) if CACHE.exists() else {}
    todo = {i: sorted(set().union(*(said[a][i] for a in ARMS)) - set(yes.get(str(i), {}))) for i in ids}
    todo = {i: n for i, n in todo.items() if n and i in paths}
    attrs.MODEL, cv.YESNO = "qwen3-vl", Q
    with bench.card() as smi:
        t0, k = time.time(), 0
        for i, r in util.tmap(lambda i: (i, cv.ask("yesno-img", paths[i], todo[i])), list(todo),
                              workers=attrs.PARALLEL):
            if r:
                yes.setdefault(str(i), {}).update(r["yes"])
            k += 1
            if k % 100 == 0:
                json.dump(yes, open(CACHE, "w"))
                print(f"  {k}/{len(todo)} images, {len(cv.PREFILL) / (time.time() - t0):.1f} req/s", flush=True)
        secs = time.time() - t0
    json.dump(yes, open(CACHE, "w"))
    if todo:
        # after the block: `card` fills its dict on exit
        print(f"{len(cv.PREFILL)} requests, {len(cv.PREFILL) / secs:.1f} req/s"
              f" | card {smi.get('util', 0):.0f}% util, {smi.get('watts', 0):.0f}W")
    rng = np.random.default_rng(139)
    for name, keep in (("all rows", ids), ("gated scene rows", [i for i in ids if i in scene])):
        print(f"\n{name}: {len(keep)}")
        print(f"{'arm':28s} {'words':>5s} {'nouns':>5s}  judged absent [95%]      corrected  absent nouns/caption"
              "  captions with one")
        W = [np.bincount(rng.integers(0, len(keep), len(keep)), minlength=len(keep)) for _ in range(1000)]
        for a in ARMS:
            # (nouns, of them judged absent) per image; an image whose answer
            # is missing counts for neither
            N = np.array([[len(said[a][i]), sum(yes.get(str(i), {}).get(n, 1) < 0.5 for n in said[a][i])]
                          for i in keep])
            r = N[:, 1].sum() / N[:, 0].sum()
            # over images: the nouns of one caption are not independent
            lo, hi = np.percentile([(w @ N[:, 1]) / (w @ N[:, 0]) for w in W], [2.5, 97.5])
            words = np.median([len(text[a][i].split()) for i in keep if text[a].get(i)])
            lo1, hi1 = util.ci(int((N[:, 1] > 0).sum()), len(keep))
            print(f"{a:28s} {words:5.0f} {N[:, 0].mean():5.1f}  {r:.3f} [{lo:.3f}, {hi:.3f}]"
                  f"   {max(0, (r - FALSE_NO) / (SENS - FALSE_NO)):9.3f}  {N[:, 1].mean():20.2f}"
                  f"  {(N[:, 1] > 0).mean():.3f} [{lo1:.3f}, {hi1:.3f}]")


def deal(n=100):
    """The owner's chips for the same claims: every noun any arm wrote about an
    image, on `content_chips`' card, so default /label serves it. Whole images
    and not a sample of chips, so each arm's rate on them needs no weights;
    `n` gated scene rows (the rows prose is written for) and `n` others, the
    first by `evalset`'s order, so a re-run after a new arm lands on the same
    images and adds only that arm's new nouns - an answered chip keeps its
    verdict and the card comes back for the rest. Its own `source`:
    `content_chips.judged` reads its own deck only, so the scorers cited
    against that deck keep their population."""
    db = dbmod.connect()
    ids, text, said, _, scene, gated = load(db)
    yes = json.load(open(CACHE)) if CACHE.exists() else {}
    taken = {r[0] for r in db.execute("SELECT image_id FROM image_facts WHERE attr = ? AND source <> ?"
                                      " AND image_id = ANY(?)", (CARD, SOURCE, ids))}
    pool = [i for i in ids if i in gated and i not in taken]
    pick = [i for i in pool if i in scene][:n] + [i for i in pool if i not in scene][:n]
    # a re-deal keeps its images: the scene head is still writing, 10 more of
    # these rows crossed 0.5 between two deals and the first-n pick moved by 4
    have = {r[0] for r in db.execute("SELECT image_id FROM image_facts WHERE attr = ? AND source = ?", (CARD, SOURCE))}
    pick = [i for i in ids if i in have] or pick
    print(f"{len(gated)} gated of {len(ids)}, {len(taken)} on the other deck, {len(scene)} scene;"
          f" dealing {len(pick)}")
    rows = []
    for i in pick:
        tags = {w: [a for a in text if w in said[a][i]] for w in sorted(set().union(*(said[a][i] for a in DECK)))}
        # `vocab` 0: these nouns are the captions' own, not a vocabulary's
        rows.append((i, CARD, SOURCE, json.dumps(
            {"tags": tags, "wd": {}, "cap": {a: sorted(said[a][i]) for a in text}, "vocab": 0,
             "judge": {w: yes.get(str(i), {}).get(w) for w in tags}}), 0.0, dbmod.utcnow()))
    db.executemany(pg.FACT, rows)
    db.commit()
    print(f"{len(rows)} cards, {sum(len(json.loads(r[3])['tags']) for r in rows)} chips -> /label")


def chips(db):
    """({image: its card}, {(image, noun): the owner's newest answer})."""
    cards = {i: json.loads(v) for i, v in db.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = ? AND source = ?", (CARD, SOURCE))}
    ok = {}
    for i, m, v in db.execute("SELECT image_id, model, ok FROM verdicts WHERE model LIKE 'noun:%'"
                              " AND image_id = ANY(?) ORDER BY at", (list(cards),)):
        ok[i, m[len(PREFIX):]] = bool(v)
    return cards, ok


def cut(db, keep=KEEP):
    """fn(image, noun, P(yes)) -> drop it? `content_chips.vlm`'s score (the
    noun head on the stored vector + 4 x the judge), cut where `keep` of the
    owner's present nouns pass; a noun outside the head's vocabulary is cut on
    the judge alone at the same share. Two numbers fitted on the chips that
    then grade the arm, so its present-kept share is `keep` by construction
    and only its absent share is a reading."""
    import content_chips as cc
    cards, ok = chips(db)
    cc.heads(db, [(i, 0, 0, c) for i, c in cards.items()])
    db.rollback()
    yes = json.load(open(CACHE))

    def both(i, w, p):
        if w in cc.HEADCOL and "heads" in cards.get(i, ()):
            return float(cards[i]["heads"]["plain"][cc.HEADCOL[w]]) + 4 * p

    P = [(p, both(i, w, p)) for (i, w), o in ok.items() for p in [yes.get(str(i), {}).get(w)] if o and p is not None]
    cj = np.quantile([p for p, _ in P], 1 - keep)
    cb = np.quantile([b for _, b in P if b is not None], 1 - keep)
    print(f"cut at {keep} of {len(P)} present nouns: head + 4 judge < {cb:.3f}, judge alone < {cj:.3f}")
    return lambda i, w, p: p < cj if both(i, w, p) is None else both(i, w, p) < cb


def owner():
    """The same table on the owner's answers, and the judge against them on
    these chips. An arm is read on the images where every one of its nouns has
    an answer."""
    db = dbmod.connect()
    cards, ok = chips(db)
    scene = {r[0] for r in db.execute("SELECT image_id FROM image_facts WHERE attr = 'bg:scene'"
                                      " AND source = 'head' AND conf >= 0.5 AND image_id = ANY(?)", (list(cards),))}
    print(f"{len(ok)} answered chips of {sum(len(c['tags']) for c in cards.values())} on {len(cards)} cards")
    # off the cache, not the card: a re-deal with a shorter `DECK` drops the
    # judge's answer for a chip the owner already gave theirs
    yes = json.load(open(CACHE))
    J = [(ok[i, w], p >= 0.5) for (i, w) in ok for p in [yes.get(str(i), {}).get(w)] if p is not None]
    if J:
        absent = [j for o, j in J if not o]
        present = [j for o, j in J if o]
        for name, k, d in (("judge says no | owner says absent", sum(not j for j in absent), len(absent)),
                           ("judge says no | owner says present", sum(not j for j in present), len(present)),
                           ("owner says absent | judge says no", sum(not j for j in absent),
                            sum(not j for _, j in J))):
            lo, hi = util.ci(k, d) if d else (0, 1)
            print(f"  {name}: {k}/{d} = {k / max(d, 1):.3f} [{lo:.3f}, {hi:.3f}]")
    arms = sorted({a for c in cards.values() for a in c["cap"]})
    for name, keep in (("all cards", list(cards)), ("scene", [i for i in cards if i in scene]),
                       ("not scene", [i for i in cards if i not in scene])):
        print(f"\n{name}: {len(keep)}")
        print(f"{'arm':28s} {'imgs':>4s} {'nouns':>5s}  absent/noun  present nouns/caption  absent nouns/caption"
              "  captions with one [95%]  | any answered noun: absent")
        for a in arms:
            # the arm's answered nouns wherever they fall: a preliminary read
            # while few cards are whole, and tilted to the nouns an arm shares
            # with the arms dealt first (answered first, and likelier present)
            A = [ok[i, w] for i in keep for w in cards[i]["cap"].get(a, ()) if (i, w) in ok]
            N = np.array([[len(cards[i]["cap"][a]), sum(not ok[i, w] for w in cards[i]["cap"][a])]
                          for i in keep if a in cards[i]["cap"] and all((i, w) in ok for w in cards[i]["cap"][a])])
            if not len(N):
                if A:
                    print(f"{a:28s} {0:4d} {'':83s}  | {len(A) - sum(A)}/{len(A)} = {1 - sum(A) / len(A):.3f}")
                continue
            lo, hi = util.ci(int((N[:, 1] > 0).sum()), len(N))
            print(f"{a:28s} {len(N):4d} {N[:, 0].mean():5.1f}  {N[:, 1].sum() / max(N[:, 0].sum(), 1):11.3f}"
                  f"  {(N[:, 0] - N[:, 1]).mean():21.2f}  {N[:, 1].mean():20.2f}"
                  f"  {(N[:, 1] > 0).mean():.3f} [{lo:.3f}, {hi:.3f}]"
                  f"  | {len(A) - sum(A)}/{len(A)} = {1 - sum(A) / max(len(A), 1):.3f}")
    # the filter against the arm it edited, on the cards whole for both: the
    # two rows above are different cards, and a rewrite that added a noun is
    # not whole until that noun is answered
    whole = lambda a, i: a in cards[i]["cap"] and all((i, w) in ok for w in cards[i]["cap"][a])  # noqa: E731
    print(f"\n{'paired, cards whole for both':28s} {'imgs':>4s}  absent/noun: base -> arm   present nouns/caption"
          "   captions with one   new nouns unanswered")
    for base in FILTER:
        for arm in (f"{base} drop", f"{base} filter"):
            both = [i for i in cards if whole(base, i) and whole(arm, i)]
            new = sum((i, w) not in ok for i in cards for w in set(cards[i]["cap"].get(arm, ())) - set(cards[i]["cap"].get(base, ())))
            if not both:
                continue
            n = {a: np.array([[len(cards[i]["cap"][a]), sum(not ok[i, w] for w in cards[i]["cap"][a])] for i in both])
                 for a in (base, arm)}
            r = lambda a: n[a][:, 1].sum() / max(n[a][:, 0].sum(), 1)  # noqa: E731
            p = lambda a: (n[a][:, 0] - n[a][:, 1]).mean()  # noqa: E731
            lo, hi = util.ci(int((n[arm][:, 1] > 0).sum()), len(both))
            print(f"{arm:28s} {len(both):4d}  {r(base):.3f} -> {r(arm):.3f}             {p(base):.2f} -> {p(arm):.2f}"
                  f"          {(n[base][:, 1] > 0).mean():.3f} -> {(n[arm][:, 1] > 0).mean():.3f} [{lo:.3f}, {hi:.3f}]   {new}")


def filt():
    """Step 2 of entry 140, on the owner's chips: which score already in hand
    tells an invented noun from a present one, and what dropping the low end
    leaves. Pooled over open-vocabulary nouns (no noun has `MIN_SIDE` chips
    here), intervals over images. The label is the owner's and no scorer saw
    it; the chips are the union of `DECK`'s nouns, so `arms` is the only scorer
    that is partly the deal."""
    from sklearn.metrics import roc_auc_score

    import content_chips as cc
    db = dbmod.connect()
    cards, ok = chips(db)
    rows = [(i, w, o, cards[i]) for (i, w), o in ok.items()]
    yes = json.load(open(CACHE))
    nlp, wit = _nlp(), {}
    for m in ("florence2", "wd-tagger", "joycaption"):
        got = db.execute("SELECT image_id, text FROM captions WHERE model = ? AND image_id = ANY(?)",
                         (m, list(cards))).fetchall()
        wit[m] = dict(zip([r[0] for r in got], nouns([r[1] for r in got], nlp)))
    S = {"judge P(yes)": lambda w, c, i: yes.get(str(i), {}).get(w),
         "arms writing it (of 17)": lambda w, c, i: sum(w in v for v in c["cap"].values()),
         "other captioners writing it (of 3)": lambda w, c, i: sum(w in wit[m].get(i, ()) for m in wit),
         **{m: lambda w, c, i, m=m: (w in wit[m][i]) if i in wit[m] else None for m in wit}}
    for k, f in cc.heads(db, rows).items():
        S[k] = lambda w, c, i, f=f: f(w, c) if w in cc.HEADCOL and "heads" in c else None
    db.rollback()
    S["judge + other captioners"] = lambda w, c, i: None if S["judge P(yes)"](w, c, i) is None else (
        S["judge P(yes)"](w, c, i) + S["other captioners writing it (of 3)"](w, c, i) / 3)
    rng = np.random.default_rng(140)
    print(f"{len(rows)} chips on {len({r[0] for r in rows})} images, {sum(not r[2] for r in rows)} absent")
    print(f"{'scorer':36s} chips  AUC present over absent [95%]")
    for name, f in S.items():
        R = [(i, o, float(s)) for i, w, o, c in rows for s in [f(w, c, i)] if s is not None]
        if len({o for _, o, _ in R}) < 2:
            continue
        by = {}
        for i, o, s in R:
            by.setdefault(i, []).append((o, s))
        imgs, bs = list(by), []
        for _ in range(1000):
            y, x = zip(*[r for i in rng.choice(imgs, len(imgs)) for r in by[i]])
            if len(set(y)) == 2:
                bs.append(roc_auc_score(y, x))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{name:36s} {len(R):5d}  {roc_auc_score([o for _, o, _ in R], [s for _, _, s in R]):.3f}"
              f" [{lo:.3f}, {hi:.3f}]")
    # at a fixed share of the present nouns kept, so scorers on different
    # scales compare; on the chips every one of them scores (the head's 2,000
    # nouns). w = 4 is `content_chips.vlm`'s, fixed before this deck existed
    S["head:plain + 4 judge"] = lambda w, c, i: None if S["judge P(yes)"](w, c, i) is None or S["head:plain"](
        w, c, i) is None else S["head:plain"](w, c, i) + 4 * S["judge P(yes)"](w, c, i)
    ops = ("judge P(yes)", "head:plain", "head:plain + 4 judge", "arms writing it (of 17)")
    R = [(o, [float(S[k](w, c, i)) for k in ops]) for i, w, o, c in rows
         if all(S[k](w, c, i) is not None for k in ops)]
    y, X = np.array([o for o, _ in R]), np.array([x for _, x in R])
    print(f"\n{len(R)} chips every scorer reads, {1 - y.mean():.3f} absent: absent among the nouns kept [95%]"
          " (absent nouns dropped)")
    print(f"{'present nouns kept':36s}" + "".join(f"{q:>28.2f}" for q in (0.95, 0.9, 0.8)))
    for j, k in enumerate(ops):
        out = ""
        for q in (0.95, 0.9, 0.8):
            keep = X[:, j] >= np.quantile(X[y, j], 1 - q)
            lo, hi = util.ci(int((~y[keep]).sum()), int(keep.sum()))
            out += f"  {(~y[keep]).mean():.3f} [{lo:.3f}, {hi:.3f}] ({1 - (~y[keep]).sum() / (~y).sum():.2f})"
        print(f"{k:36s}{out}")


def held():
    """Entry 140 (a): the filter read on cards none of whose chips existed when
    `cut` was placed. `cut` is fitted on the same chips that then grade the
    arm, so § 14hy's rows were partly the cut fitting itself; a card is
    "fit" if any of its chips was answered before 2026-10-11 (§ 14hy's 783).
    Paired over images, bootstrap seed 0."""
    db = dbmod.connect()
    cards, ok = chips(db)
    old = {r[0] for r in db.execute("SELECT DISTINCT image_id FROM verdicts WHERE model LIKE 'noun:%%'"
                                    " AND at < '2026-10-11' AND image_id = ANY(?)", (list(cards),))}
    whole = lambda a, i: a in cards[i]["cap"] and all((i, w) in ok for w in cards[i]["cap"][a])  # noqa: E731
    rng = np.random.default_rng(0)
    pairs = [(b, f"{b} {k}") for b in FILTER for k in ("drop", "filter")]
    pairs += [("stored qwen3-vl", "strict"), ("merge + image", "merge + image verify")]

    def stat(m):
        pb, pa = (m[:, 0] - m[:, 1]).sum(), (m[:, 2] - m[:, 3]).sum()
        rb, ra = m[:, 1].sum() / m[:, 0].sum(), m[:, 3].sum() / max(m[:, 2].sum(), 1)
        return rb, ra, ra - rb, pa / pb
    for base, arm in pairs:
        for name, keep in (("all", cards), ("held-out", [i for i in cards if i not in old]), ("fit", old)):
            both = [i for i in keep if whole(base, i) and whole(arm, i) and cards[i]["cap"][base]]
            if len(both) < 10:
                continue
            n = np.array([[len(cards[i]["cap"][a]), sum(not ok[i, w] for w in cards[i]["cap"][a])]
                          for i in both for a in (base, arm)]).reshape(len(both), 4)
            B = np.array([stat(n[rng.integers(0, len(n), len(n))]) for _ in range(2000)])
            s, (lo, hi) = stat(n), np.percentile(B, [2.5, 97.5], axis=0)
            print(f"{arm:22s} vs {base:16s} {name:8s} {len(both):3d}  {s[0]:.3f} -> {s[1]:.3f}  {s[2]:+.3f}"
                  f" [{lo[2]:+.3f}, {hi[2]:+.3f}]  present kept {s[3]:.3f} [{lo[3]:.3f}, {hi[3]:.3f}]")


def combine():
    """Does a combiner fitted on the owner's chips (GroupKFold by image) beat
    `cut`'s hand-set head + 4 x judge? Read as AUC and as the absent share at
    `KEEP` of present nouns, which is the number the filter lives on."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    import content_chips as cc
    db = dbmod.connect()
    cards, ok = chips(db)
    rows = [(i, w, o, cards[i]) for (i, w), o in ok.items()]
    yes = json.load(open(CACHE))
    nlp, wit = _nlp(), {}
    for m in ("florence2", "wd-tagger"):
        got = db.execute("SELECT image_id, text FROM captions WHERE model = ? AND image_id = ANY(?)",
                         (m, list(cards))).fetchall()
        wit[m] = dict(zip([r[0] for r in got], nouns([r[1] for r in got], nlp)))
    H = cc.heads(db, rows)
    db.rollback()
    lg = lambda p: np.log((p + 1e-4) / (1 - p + 1e-4))  # noqa: E731
    R = []
    for i, w, o, c in rows:
        p = yes.get(str(i), {}).get(w)
        if p is None or w not in cc.HEADCOL or "heads" not in c:
            continue
        hp = H["head:plain"](w, c)
        R.append((i, o, [p, lg(p), hp, H["head:feature"](w, c), H["head:zeroshot"](w, c),
                         sum(w in v for v in c["cap"].values()), len(c["tags"]),
                         w in wit["florence2"].get(i, ()), w in wit["wd-tagger"].get(i, ()),
                         # the noun against the rest of its card: the list ruler's signal
                         hp - np.mean([H["head:plain"](x, c) for x in c["tags"] if x in cc.HEADCOL])]))
    g, y = np.array([r[0] for r in R]), np.array([r[1] for r in R])
    X = np.array([r[2] for r in R], float)
    base = X[:, 2] + 4 * X[:, 0]
    cv10 = GroupKFold(10)
    fit = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegressionCV(cv=5, max_iter=2000)), X, y,
                            groups=g, cv=cv10, method="decision_function")
    gb = cross_val_predict(lgb.LGBMClassifier(n_estimators=150, num_leaves=7, learning_rate=0.03,
                                              min_child_samples=20, n_jobs=4, verbose=-1),
                           X, y, groups=g, cv=cv10, method="predict_proba")[:, 1]
    rng, imgs = np.random.default_rng(0), np.unique(g)
    idx = {i: np.flatnonzero(g == i) for i in imgs}

    def at(s, yy):
        k = s >= np.quantile(s[yy], 1 - KEEP)
        return (~yy[k]).mean()
    print(f"{len(y)} chips, {len(imgs)} images, {1 - y.mean():.3f} absent")
    for name, s in (("judge", X[:, 0]), ("head + 4 judge", base), ("logistic CV", fit), ("lightgbm CV", gb)):
        B = []
        for _ in range(2000):
            j = np.concatenate([idx[i] for i in rng.choice(imgs, len(imgs))])
            B.append((roc_auc_score(y[j], s[j]) - roc_auc_score(y[j], base[j]), at(s[j], y[j]) - at(base[j], y[j])))
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        a = roc_auc_score(y, s)
        print(f"{name:16s} AUC {a:.3f}  vs head+4judge {a - roc_auc_score(y, base):+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]"
              f"   absent@{KEEP} {at(s, y):.3f}  diff {at(s, y) - at(base, y):+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    {"main": main, "owner": owner, "filt": filt, "held": held, "combine": combine, "deal": lambda: deal(*map(int, sys.argv[2:]))}[cmd]()

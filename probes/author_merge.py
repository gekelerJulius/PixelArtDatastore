"""Entry 109: is the same handle on two sites the same artist?

`score` lists every handle that is a person on two site families with a live
image on both, and scores each pair of keys by the cosine of the two authors'
centroids (<= PER live images a side) in three spaces: SigLIP2 and the two
heads `author_space.py` fit. The null is the same keys paired with the *next*
handle's, so it has the same sites and image counts and a different person.
The space whose candidates stand furthest from that null (AUC; the candidates
are a mixture, so it is a ranking of spaces, not an accuracy) is the score.

`deck` appends CARDS of them to the "same hand?" deck, evenly over the score's
rank, each with up to MORE further images a side.

`apply` reads the answers and takes the lowest cut where the 95% upper bound of
"different" among the answered cards at or above it is <= 5% - the owner's bar -
and writes `author_alias` rows: `handle+space` for every candidate above the
cut, `human` for a pair the owner called the same below it. `pad authors`
then resolves them. A re-run replaces its own rows, so a moved cut is one
command; nothing else is touched.

`shared` reads the merges `author.reposts` wrote without a card - one handle on
two sites inside one proved copy or recolour family, origin `handle+copy` - and
asks whether the author space agrees: the candidates' score, merged against not.

    taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python -m probes.author_merge score
    .venv/bin/python -m probes.author_merge deck
    .venv/bin/python -m probes.author_merge apply
    .venv/bin/python -m probes.author_merge shared
"""
import json
import sys

import numpy as np

from pad import db as dbmod
from pad.util import ci
from probes import author_hand, author_space

PER, MORE, CARDS, BAR = 10, 4, 150, 0.05
FILE = dbmod.STORE / "author_hand" / "merge.json"


def score():
    from sklearn.metrics import roc_auc_score
    c = dbmod.connect()
    rows = c.execute(
        "WITH a AS (SELECT a.author, a.image_id, row_number() OVER"
        " (PARTITION BY a.author ORDER BY a.image_id) k FROM image_author a"
        " JOIN images i ON i.id = a.image_id WHERE i.state = 'live' AND a.kind = 'person'"
        " AND a.source = 'scrape'), h AS (SELECT substr(author, strpos(author, '/') + 1) h"
        " FROM a WHERE k = 1 GROUP BY 1 HAVING count(*) > 1)"
        " SELECT author, image_id FROM a WHERE k <= ? AND"
        " substr(author, strpos(author, '/') + 1) IN (SELECT h FROM h)", (PER,)).fetchall()
    by = {}
    for a, i in rows:
        by.setdefault(a, []).append(i)
    ids = np.array([i for v in by.values() for i in v])
    x, ok = author_space.vecs(c, ids)
    at = dict(zip(ids[ok].tolist(), range(ok.sum())))
    heads = np.load(author_space.HEAD / "head.npz")
    spaces = {"siglip2": x, **{k: author_space._unit(x @ heads[k]) for k in heads.files}}

    def centre(v, key):
        m = v[[at[i] for i in by[key] if i in at]].mean(0)
        return m / np.linalg.norm(m)

    handles = {}
    for k in by:
        if any(i in at for i in by[k]):
            handles.setdefault(k.split("/", 1)[1], []).append(k)
    pairs = [(a, b) for v in handles.values() for n, a in enumerate(sorted(v)) for b in sorted(v)[n + 1:]]
    # the same site pair, a different handle: the next candidate with these two families
    fam = lambda p: (p[0].split("/")[0], p[1].split("/")[0])  # noqa: E731
    null = []
    for n, p in enumerate(pairs):
        q = next((q for q in pairs[n + 1:] + pairs[:n] if fam(q) == fam(p)), None)
        if q:
            null.append((p[0], q[1]))
    best = (0, None)
    for name, v in spaces.items():
        s = [float(centre(v, a) @ centre(v, b)) for a, b in pairs]
        z = [float(centre(v, a) @ centre(v, b)) for a, b in null]
        auc = roc_auc_score([1] * len(s) + [0] * len(z), s + z)
        print(f"{name:>9}: candidates p50 {np.median(s):.3f}, null p50 {np.median(z):.3f}"
              f" p95 {np.percentile(z, 95):.3f}, AUC {auc:.3f};"
              f" {np.mean(np.array(s) > np.percentile(z, 95)):.1%} of candidates above the null's p95")
        best = max(best, (auc, name, s))
    print(f"{len(pairs):,} candidates, {len(null):,} null pairs; scored in {best[1]}")
    FILE.write_text(json.dumps(
        [{"a": a, "b": b, "score": s, "ids_a": by[a], "ids_b": by[b]}
         for (a, b), s in sorted(zip(pairs, best[2]), key=lambda t: -t[1])]))


def deck():
    cand = json.loads(FILE.read_text())
    have = json.loads(author_hand.FILE.read_text())
    keys = {(c["a"], c["b"]) for c in have}
    new = []
    for m in cand[::max(1, len(cand) // CARDS)][:CARDS]:
        a, b = m["ids_a"], m["ids_b"]
        if a[0] > b[0]:                 # the answer log keys a pair smaller id first
            a, b = b, a
        if (a[0], b[0]) not in keys:
            new.append({"a": a[0], "b": b[0], "more_a": a[1:1 + MORE], "more_b": b[1:1 + MORE]})
    # interleaved, so a run of merge cards does not say what they are
    step = max(1, len(have) // max(1, len(new)))
    for n, card in enumerate(new):
        have.insert(min(len(have), n * (step + 1)), card)
    author_hand.FILE.write_text(json.dumps(have))
    print(f"{len(new)} merge cards added, {len(have)} in {author_hand.FILE}")


def apply():
    c = dbmod.connect()
    cand = json.loads(FILE.read_text())
    said = {(a, b): v for a, b, v in c.execute(
        "SELECT DISTINCT ON (image_id, other_id) image_id, other_id, value FROM answers"
        " WHERE task = 'hand' ORDER BY image_id, other_id, at DESC")}
    got = []
    for m in cand:                      # highest score first
        v = said.get(tuple(sorted((m["ids_a"][0], m["ids_b"][0]))))
        if v in ("same", "different"):
            got.append((m["score"], v == "different"))
    cut, n, k = None, 0, 0
    for s, wrong in got:
        n, k = n + 1, k + wrong
        if ci(k, n)[1] <= BAR:
            cut, at = s, (k, n)
    print(f"{len(got)} cards answered, {sum(w for _, w in got)} called different")
    c.execute("DELETE FROM author_alias WHERE origin IN ('handle+space', 'human')")
    rows = []
    if cut is not None:
        print(f"cut {cut:.3f}: {at[0]}/{at[1]} wrong above it, upper bound {ci(*at)[1]:.3f}")
        rows = [(m["a"], m["b"], "handle+space", m["score"]) for m in cand if m["score"] >= cut]
    else:
        print(f"no cut meets the {BAR:.0%} bar; only the owner's own 'same' answers merge")
    auto = {r[:2] for r in rows}
    rows += [(m["a"], m["b"], "human", m["score"]) for m in cand if (m["a"], m["b"]) not in auto
             and said.get(tuple(sorted((m["ids_a"][0], m["ids_b"][0])))) == "same"]
    c.executemany("INSERT INTO author_alias (a, b, origin, score, at) VALUES (?, ?, ?, ?, ?)",
                  [r + (dbmod.utcnow(),) for r in rows])
    c.commit()
    print(f"{len(rows)} alias rows written ({len(auto)} by score); run `pad authors` to resolve")


def shared():
    from sklearn.metrics import roc_auc_score
    c = dbmod.connect()
    got = {tuple(r) for r in c.execute("SELECT a, b FROM author_alias WHERE origin = 'handle+copy'")}
    cand = json.loads(FILE.read_text())
    hit = [(m["a"], m["b"]) in got for m in cand]
    s = np.array([m["score"] for m in cand])
    h = np.array(hit)
    lo, hi = ci(int(h.sum()), len(h))
    print(f"{len(got):,} handle+copy aliases; {h.sum()} of {len(h)} scored candidates"
          f" = {h.mean():.3f} [{lo:.3f}, {hi:.3f}] share a family")
    print(f"score p50 {np.median(s[h]):.3f} sharing a family, {np.median(s[~h]):.3f} not;"
          f" AUC {roc_auc_score(h, s):.3f}")
    for fam, n in c.execute(
            "SELECT split_part(a, '/', 1) || '+' || split_part(b, '/', 1), count(*)"
            " FROM author_alias WHERE origin = 'handle+copy' GROUP BY 1 ORDER BY 2 DESC"):
        print(f"  {fam}: {n:,}")


if __name__ == "__main__":
    {"shared": shared, "score": score, "deck": deck, "apply": apply}[sys.argv[1]]()

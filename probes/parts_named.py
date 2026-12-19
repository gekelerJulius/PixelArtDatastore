"""Entry 119's kill-gate: can a part be named by its corpus neighbours?

The corpus already holds images that *are* a head, a sword, a hand. So a part
cut out of a sprite and embedded alone with SigLIP2 may be nameable by the
nouns its nearest neighbours in `emb_image` were captioned with - no teacher,
no grounding model (the three measured ones lost, § 14n).

**A part** is free and exact: `variants.parts` reads which colours of a
recolour family move together, and `variants.crop` cuts one out. Most
families recolour the whole sprite or its backdrop, which is no part, so a
part is kept only between `SHARE` of the image's pixels with a box under
`BOX` of its area, one per family, from families whose representative passes
both gates (`pg.gate_sql()`), so no card shows the owner a non-pixel-art image.

**Three arms name each crop**, over the one vocabulary `content_chips.py`
deals from (`content_vocab.json`'s wide list):

* `neighbours` - the `K` nearest live images to the crop's vector, the crop's
  own family excluded (it holds the same part inside the same sprite), each
  naming the nouns of all its captions. A noun is ranked by its binomial z
  against the base rate of the same reading on random captioned images, and
  needs `MIN_K` neighbours: one neighbour's rare noun is a z of 8 and names
  nothing.
* `zeroshot` - the crop's cosine to SigLIP2's text tower on "pixel art of a
  {noun}", `content_heads.TEMPLATE`.
* `prior` - the first vocabulary noun of the whole image's own caption, the
  subject as its captioner named it. What a namer that never looked at the
  crop would say.

**The card** is the image, the crop beside it, and each arm's top noun as a
chip with no source shown: "is this what the cut-out part shows?". Answers are
`part:<noun>` verdicts.

**The read, written before a card is answered.** Each arm's share of top nouns
judged right, `util.ci`; then the paired difference neighbours - other arm,
bootstrapped over cards. The entry's yardstick is that difference clearing
zero on the **non-circular subset**: the cards where no noun judged right is
one the whole image's captions already name. On the rest "character" names
the crop because the crop is most of the character, and the prior wins by
construction. 300 cards bound a paired difference to about +-0.07 (two arms
that disagree on half the cards, sd ~0.6), so a lead under that reads as a tie
and the tally prints the interval it actually got.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/parts_named.py --draw 300
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/parts_named.py --deal
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/parts_named.py --tally
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pad import db as dbmod, pg, util, variants

sys.path.insert(0, str(Path(__file__).parent))
from content_chips import BG, NOT_CONTENT, RX, _nlp, load_vocab  # noqa: E402
from content_heads import TEMPLATE  # noqa: E402

OUT = Path(__file__).with_name("parts_named.json")
CARD, PREFIX, SOURCE = "parts:card", "part:", "probe:parts"
ARMS = ("neighbours", "zeroshot", "prior")
CAPS = ("qwen3-vl", "merged", "florence2")   # the prior reads the first it finds
K, MIN_K = 32, 2
SHARE, BOX = (0.02, 0.40), 0.50
MIN_PX, MIN_SIDE, MAX_SIDE = 32, 6, 512
BASE_N = 5000


def named(texts, nlp, V):
    """[vocabulary nouns in the order the text names them] per text - what
    `content_chips.nouns` returns as a set, kept in order for the prior."""
    clean = (RX.sub(" ", BG.sub(" ", t or "")) for t in texts)
    out = []
    for doc in nlp.pipe(clean, batch_size=256):
        ws = [w.lemma_.lower() for w in doc if w.pos_ == "NOUN" and w.lemma_.isalpha()]
        out.append(list(dict.fromkeys(w for w in ws if w in V and w not in NOT_CONTENT)))
    return out


def eligible(path, family):
    """The parts of `path` worth a card, as `variants.parts` dicts with `share`
    and `box` added; `family` is its recolour family, representative first."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    if max(w, h) > MAX_SIDE:
        return []
    out = []
    for p in variants.parts(family):
        share = p["pixels"] / (w * h)
        if not p["varies_in"] or p["pixels"] < MIN_PX or not SHARE[0] <= share <= SHARE[1]:
            continue
        got = variants.crop(path, p["colours"])
        if got is None:
            continue
        x0, y0, x1, y1 = got[1]
        if min(x1 - x0, y1 - y0) < MIN_SIDE or (x1 - x0) * (y1 - y0) > BOX * w * h:
            continue
        out.append(dict(p, share=round(share, 4), box=got[1]))
    return out


def z_rank(counts, n, base):
    """Nouns by binomial z of `counts[noun]` in `n` captioned neighbours
    against `base[noun]`, best first; a noun under MIN_K neighbours is out."""
    z = {w: (k - n * base[w]) / (n * base[w] * (1 - base[w])) ** 0.5
         for w, k in counts.items() if k >= MIN_K}
    return sorted(z, key=lambda w: -z[w])


def caption_nouns(db, ids, nlp, V):
    """{image: {model: [nouns in order]}} over CAPS."""
    rows = db.execute("SELECT image_id, model, text FROM captions"
                      " WHERE image_id = ANY(?) AND model = ANY(?)",
                      (list(ids), list(CAPS))).fetchall()
    out = {}
    for (i, m, _), ws in zip(rows, named([t for _, _, t in rows], nlp, V)):
        out.setdefault(i, {})[m] = ws
    return out


def draw(db, n):
    from PIL import Image
    from pgvector import HalfVector
    from pad import embed
    V = load_vocab(wide=True)
    Vs = set(V)
    fams = db.execute(
        "SELECT g.id, g.rep FROM groups g JOIN images i ON i.id = g.rep"
        f" WHERE g.kind = 'variant' AND i.state = 'live' AND {pg.gate_sql()}"
        " ORDER BY (g.id * 2654435761) % 1000003").fetchall()
    print(f"{len(fams):,} gated recolour families", flush=True)
    rng, cards, seen = random.Random(0), [], 0
    for gid, rep in fams:
        if len(cards) >= n:
            break
        seen += 1
        mem = db.execute(
            "SELECT i.id, i.clean_path FROM membership m JOIN images i ON i.id = m.image_id"
            f" WHERE m.group_id = ? AND i.clean_path IS NOT NULL AND {pg.LIVE}"
            " ORDER BY (i.id <> ?), i.id LIMIT 16", (gid, rep)).fetchall()
        if len(mem) < 2 or mem[0][0] != rep:
            continue
        paths = [p for _, p in mem]
        try:
            # `parts` compares pixel for pixel and opens without `fit`, so the
            # files decide whether they line up, not the rows
            if len({Image.open(p).size for p in paths}) != 1:
                continue
            ps = eligible(paths[0], paths)
        except Exception:
            continue
        if not ps:
            continue
        p = rng.choice(ps)
        cards.append({"id": rep, "family": gid, "members": [i for i, _ in mem],
                      "path": paths[0], "colours": p["colours"], "box": p["box"],
                      "share": p["share"]})
        if len(cards) % 50 == 0:
            print(f"  {len(cards)} parts from {seen:,} families", flush=True)
    print(f"{len(cards)} parts from {seen:,} families ({len(cards) / max(seen, 1):.1%} carry one)",
          flush=True)

    t = time.time()
    X = embed.images([variants.crop(c["path"], c["colours"])[0] for c in cards])
    print(f"{len(X)} crops embedded in {time.time() - t:.0f}s", flush=True)
    T = embed.query_text([TEMPLATE.format(w) for w in V])
    print(f"{len(V)} nouns through the text tower, {time.time() - t:.0f}s", flush=True)

    db.execute("SET hnsw.iterative_scan = relaxed_order")
    near = []
    for c, x in zip(cards, X):
        q = HalfVector(x.astype(np.float16))
        near.append([i for i, in db.execute(
            "SELECT e.image_id FROM emb_image e JOIN images i ON i.id = e.image_id"
            " AND i.state = 'live' WHERE e.image_id <> ALL(?) ORDER BY e.v <=> ? LIMIT ?",
            (c["members"], q, K))])
    # the base rate: the same reading (every caption of an image, as one set)
    # on random live ids, so a noun every caption uses is no evidence
    top = db.execute("SELECT max(id) FROM images").fetchone()[0]
    base_ids = random.Random(1).sample(range(1, top + 1), BASE_N * 8)
    want = {i for ns in near for i in ns} | {c["id"] for c in cards} | set(base_ids)
    nlp = _nlp()
    caps = caption_nouns(db, want, nlp, Vs)
    live = {i for i, in db.execute(f"SELECT id FROM images WHERE id = ANY(?) AND {pg.LIVE}",
                                   (base_ids,))}
    base_ids = [i for i in base_ids if i in caps and i in live][:BASE_N]
    df = Counter(w for i in base_ids for w in set().union(*caps[i].values()))
    base = {w: (df[w] + 1) / (len(base_ids) + 2) for w in V}
    print(f"captions read: {len(caps):,} images, base rate on {len(base_ids):,}", flush=True)

    for c, x, ns in zip(cards, X, near):
        got = [set().union(*caps[i].values()) for i in ns if i in caps]
        own = caps.get(c["id"], {})
        zs = x @ T.T
        top = {"neighbours": z_rank(Counter(w for s in got for w in s), len(got), base)[:5],
               "zeroshot": [V[j] for j in np.argsort(-zs)[:5]],
               "prior": next((own[m][:5] for m in CAPS if own.get(m)), [])}
        c["top"], c["captioned"] = top, len(got)
        c["img"] = sorted(set().union(*own.values())) if own else []
        c["tags"] = {}
        for a in ARMS:
            if top[a]:
                c["tags"].setdefault(top[a][0], []).append(a)
        del c["path"], c["members"]
    OUT.write_text(json.dumps({"k": K, "base_n": len(base_ids), "cards": cards}, indent=1) + "\n")
    agree = Counter(tuple(sorted(s)) for c in cards for s in c["tags"].values())
    print(f"{sum(len(c['tags']) for c in cards)} chips on {len(cards)} cards -> {OUT.name};"
          f" arms sharing a top noun: {dict(agree)}")


def deal(db):
    rows = [(c["id"], CARD, SOURCE, json.dumps(c), 0.0, dbmod.utcnow())
            for c in json.loads(OUT.read_text())["cards"] if c["tags"]]
    db.executemany(pg.FACT_KEEP, rows)
    db.commit()
    print(f"{len(rows)} cards dealt. Answer them at /label (or /label?q=parts)")


def read(cards, verdict, boots=2000, seed=0):
    """[(arm, k, n)] and {other arm: (diff, lo, hi, n)} for neighbours - other,
    paired over the cards where both arms named something and both were
    answered. `verdict` is {(image, noun): ok}."""
    hit = {a: {c["id"]: verdict[c["id"], c["top"][a][0]] for c in cards
               if c["top"][a] and (c["id"], c["top"][a][0]) in verdict} for a in ARMS}
    rates = [(a, sum(hit[a].values()), len(hit[a])) for a in ARMS]
    rng, diffs = np.random.default_rng(seed), {}
    for a in ARMS[1:]:
        d = np.array([hit["neighbours"][i] - hit[a][i] for i in hit[a] if i in hit["neighbours"]],
                     float)
        if len(d):
            bs = d[rng.integers(0, len(d), (boots, len(d)))].mean(1)
            diffs[a] = (d.mean(), *np.percentile(bs, [2.5, 97.5]), len(d))
    return rates, diffs


def tally(db):
    cards = {i: json.loads(v) for i, v in db.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = ? AND source = ?", (CARD, SOURCE))}
    verdict = {}
    for i, m, ok in db.execute("SELECT image_id, model, ok FROM verdicts WHERE model LIKE 'part:%'"
                               " AND image_id = ANY(?) ORDER BY at", (list(cards),)):
        verdict[i, m[len(PREFIX):]] = bool(ok)
    done = [c for c in cards.values() if all((c["id"], w) in verdict for w in c["tags"])]
    print(f"{len(done)} of {len(cards)} cards answered")
    # non-circular: nothing judged right on the card is a noun the whole
    # image's own captions already name
    open_ = [c for c in done if not any(verdict[c["id"], w] and w in c["img"] for w in c["tags"])]
    for name, cs in (("all", done), ("non-circular", open_)):
        rates, diffs = read(cs, verdict)
        print(f"  {name}: {len(cs)} cards")
        for a, k, n in rates:
            lo, hi = util.ci(k, n)
            print(f"    {a:<11}{k:>4}/{n:<4}" + (f" {k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else ""))
        for a, (d, lo, hi, n) in diffs.items():
            print(f"    neighbours - {a}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] on {n} cards")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", type=int)
    ap.add_argument("--deal", action="store_true")
    ap.add_argument("--tally", action="store_true")
    a = ap.parse_args()
    db = dbmod.connect()
    if a.draw:
        draw(db, a.draw)
    if a.deal:
        deal(db)
    if a.tally:
        tally(db)

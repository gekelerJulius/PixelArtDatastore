"""Entry 103 part 1: the style triplet deck - "which of B and C is closer in
style to A?", answered B, C or **all different**.

Author is the only free style signal, and it is confounded both ways: an artist
redraws their own subjects (so author retrieval is partly content), and one
artist draws in several styles (so same author is not always same style). This
deals the ruler that tells those apart; nothing is trained on it.

**The pool** is `visreg_eval.authors`' held-out pixilart authors (VISReg never
trained on them), train and middle tier, one image per variant family so no
candidate is a copy or a recolour of its anchor, `PER` per author. **The arms**, one candidate each per anchor A:

* `author` - the same author, the image whose florence2 caption, through `emb_text`'s
  encoder, is furthest
  from A's: same hand, different content, the confound the triplets exist to
  catch;
* `siglip2` - A's nearest SigLIP2 neighbour by another author;
* `both` - A's nearest neighbour by another author under SigLIP2 stacked with
  VISReg (`step-0070600.pt`, entry 98's +.037 mAP@10);
* `random` - another author's image, uniformly.

A card is two arms, cycled through all six pairs so each pair gets a sixth of
the deck, sides shuffled. Nothing on the page says which arm is which. The card
stores every representation's cosine of A to B and C, so `--tally` scores them
with no vectors loaded.

**The size, written before any card is answered.** Triplet accuracy near 0.7
is +-0.05 at ~320 decided cards (Clopper-Pearson), and the paired difference
between two representations is narrower, since both are asked of the same
cards. `CARDS` = 360 leaves room for "all different" answers, which decide no
order. `--tally` prints the half-width it got.

Cards are `image_facts` `style:card` rows (source `deal`) on A, written with
`FACT_KEEP`; `/style` saves the answer as `style:triplet` (source `human`).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/style_triplets.py --draw 360
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/style_triplets.py --tally
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from visreg_eval import _unit  # noqa: E402

from pad import db as dbmod, dupes, pg, util, viscache, visreg  # noqa: E402

CKPT = dbmod.STORE / "visreg/runs/main/step-0070600.pt"
CARDS = 360
PER = 10            # images an author brings to the pool, as in visreg_eval
ARMS = ("author", "siglip2", "both", "random")
PAIRS = list(itertools.combinations(ARMS, 2))
REPS = ("siglip2", "visreg", "both", "text")
CARD, ANSWER = "style:card", "style:triplet"


def pool(c):
    """(ids, author, caption, {rep: unit vectors}) for the pool, `text` not yet in it.

    Train and middle tier only: the held-out authors are 65% reject tier, which
    the captioners skip, and a style ruler is not wanted on what the generator
    will never see. `emb_text` covers 8 of these images, so the content
    distance is florence2's caption through emb_text's encoder, on the fly.
    """
    cache = viscache.Cache()
    held = cache.ids[viscache.held_out(c, cache) & (cache.hw[:, 0] > 0)]
    r = c.execute(
        "SELECT DISTINCT ON (coalesce(m.group_id, -i.id)) i.id, s.meta->>'author', k.text"
        " FROM images i JOIN image_side s ON s.image_id = i.id"
        " JOIN captions k ON k.image_id = i.id AND k.model = 'florence2'"
        " LEFT JOIN membership m ON m.image_id = i.id"
        " WHERE i.id = ANY(?) AND i.state = 'live' AND i.clean_path IS NOT NULL"
        "   AND i.tier IN ('train', 'middle')"
        " ORDER BY coalesce(m.group_id, -i.id), i.id", (held.tolist(),)).fetchall()
    r.sort()
    rng = np.random.default_rng(0)
    by = {}
    for row in r:
        by.setdefault(row[1], []).append(row)
    r = [x for v in by.values() if len(v) >= 2
         for x in (v if len(v) <= PER else [v[k] for k in sorted(rng.permutation(len(v))[:PER])])]
    r.sort()
    ids = np.array([x[0] for x in r], np.int64)
    sid, sv = dupes.vectors(c, device="cpu", where=f"image_id IN ({','.join(map(str, ids))})")
    keep = np.isin(ids, np.asarray(sid))
    ids, r = ids[keep], [x for x, k in zip(r, keep) if k]
    au, cap = np.array([x[1] for x in r]), [x[2] for x in r]
    print(f"pool: {len(ids):,} images, {len(set(au)):,} authors; VISReg on {util.device()}",
          flush=True)
    model, dev = visreg.load(CKPT)
    v = {"siglip2": _unit(sv.float().numpy()[np.searchsorted(np.asarray(sid), ids)]),
         "visreg": _unit(visreg.vectors(model, dev, cache, np.searchsorted(cache.ids, ids)))}
    v["both"] = np.hstack([v["siglip2"], v["visreg"]]) / np.sqrt(2)
    return ids, au, cap, v


def draw(n):
    from pad import embed
    c = dbmod.connect()
    ids, au, cap, v = pool(c)
    dealt = {r[0] for r in c.execute("SELECT image_id FROM image_facts WHERE attr = ?",
                                     (CARD,)).fetchall()}
    rng = np.random.default_rng(len(dealt))
    # the anchors first, so only their authors' captions are encoded: the
    # whole pool's is ~20 minutes of a 0.6B model on the CPU
    anchors = []
    for a in rng.permutation(sorted(set(au))):
        mine = np.flatnonzero(au == a)
        k = int(rng.choice(mine))
        if ids[k] not in dealt:
            anchors.append((a, k, mine))
        if len(anchors) >= n:
            break
    v["text"] = np.zeros((len(ids), 1024), np.float32)
    need = sorted({int(i) for _, _, mine in anchors for i in mine})
    v["text"][need] = embed.texts([cap[i] for i in need])
    print(f"{len(need):,} captions encoded", flush=True)
    cards = []
    for j, (a, k, mine) in enumerate(anchors):
        arm_b, arm_c = PAIRS[j % len(PAIRS)]
        other = au != a
        b = pick(arm_b, k, mine, other, v, rng, ())
        cc = pick(arm_c, k, mine, other, v, rng, (b,))
        if rng.random() < 0.5:
            (b, arm_b), (cc, arm_c) = (cc, arm_c), (b, arm_b)
        cards.append((k, b, cc, arm_b, arm_c))
    late = sorted({i for _, b, cc, *_ in cards for i in (b, cc)} - set(need))
    if late:
        v["text"][late] = embed.texts([cap[i] for i in late])
    rows = []
    for k, b, cc, arm_b, arm_c in cards:
        card = {"b": int(ids[b]), "c": int(ids[cc]), "arm_b": arm_b, "arm_c": arm_c,
                "author": str(au[k]), "author_b": str(au[b]), "author_c": str(au[cc]),
                "cos": {r: [round(float(v[r][k] @ v[r][b]), 5), round(float(v[r][k] @ v[r][cc]), 5)]
                        for r in REPS}}
        rows.append((int(ids[k]), CARD, "deal", json.dumps(card), None, dbmod.utcnow()))
    c.executemany(pg.FACT_KEEP, rows)
    c.commit()
    print(f"dealt {len(rows)} cards; /style serves them", flush=True)


def pick(arm, k, mine, other, v, rng, taken):
    """The index arm `arm` offers anchor `k`, never one already on the card."""
    bad = np.zeros(len(other), bool)
    bad[[k, *taken]] = True
    if arm == "author":
        cand = np.array([i for i in mine if not bad[i]])
        return int(cand[np.argmin(v["text"][cand] @ v["text"][k])])
    ok = other & ~bad
    if arm == "random":
        return int(rng.choice(np.flatnonzero(ok)))
    s = np.where(ok, v[arm] @ v[arm][k], -np.inf)
    return int(np.argmax(s))


def tally():
    from sklearn.metrics import roc_auc_score
    c = dbmod.connect()
    r = c.execute("SELECT d.value, h.value FROM image_facts d JOIN image_facts h"
                  " ON h.image_id = d.image_id AND h.attr = ? AND h.source = 'human'"
                  " WHERE d.attr = ? AND d.source = 'deal'", (ANSWER, CARD)).fetchall()
    cards = [(json.loads(d), json.loads(h)["pick"]) for d, h in r]
    print(f"{len(cards)} answered")
    if not cards:
        return
    none = np.array([p == "none" for _, p in cards])
    print(f"all different {none.sum()}/{len(cards)} = {none.mean():.3f} {util.ci(none.sum(), len(cards))}")
    for arm in ARMS:
        has = [(d, p) for d, p in cards if arm in (d["arm_b"], d["arm_c"])]
        won = sum(p != "none" and d["arm_" + p] == arm for d, p in has)
        nd = sum(p == "none" for _, p in has)
        print(f"  {arm:8} on {len(has):3} cards: chosen {won / max(len(has), 1):.3f}"
              f" {util.ci(won, len(has))}  all-different {nd / max(len(has), 1):.3f}"
              f" {util.ci(nd, len(has))}")
    # the owner's doubt, directly: how often the same hand is not the same style
    same = [p for d, p in cards if "author" in (d["arm_b"], d["arm_c"])]
    dec = [(d, p) for d, p in cards if p != "none"]
    hits = {}
    for rep in REPS:
        hits[rep] = np.array([(d["cos"][rep][0] >= d["cos"][rep][1]) == (p == "b") for d, p in dec])
        auc = (roc_auc_score(none, [-max(d["cos"][rep]) for d, _ in cards])
               if 0 < none.sum() < len(cards) else float("nan"))
        print(f"  {rep:8} triplet acc {hits[rep].mean():.3f} {util.ci(hits[rep].sum(), len(dec))}"
              f"  all-different AUC {auc:.3f}")
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(dec), (2000, len(dec)))
    for rep in ("visreg", "both", "text"):
        d = hits[rep].astype(float) - hits["siglip2"]
        lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
        print(f"  {rep} - siglip2: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] on {len(dec)} decided")
    print(f"  same author called all different on {sum(p == 'none' for p in same)}/{len(same)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", type=int, nargs="?", const=CARDS)
    ap.add_argument("--tally", action="store_true")
    a = ap.parse_args()
    draw(a.draw) if a.draw else tally()

"""How often does a prompt's title name a different subject from the description under it? (owner, 2026-10-30: the
DUO bench's prompt misses looked like contradictory captions.) Two places a title meets a description:

    bench     scene128_retr: the qwen3-vl title plus the florence2 description of a *retrieved* pool image
              (plan_prompts.py retrieve), so a conflict there is built in, not a caption error
    train     iris_caption's PLAN=0.5: the qwen3-vl title plus the same image's own florence2 description

The subject is a text's first noun from the noun head's 2,000-word vocabulary, containers and participles skipped.
A description agrees when the title's subject is in its first sentence, equal or one the other's WordNet hypernym
under the commonest sense (same()). The noun head's tags on the stored vector (nouns:v1, precision 0.877, § 14jd)
are the image's own witness: which of the two subjects the image carries.

2026-10-30: bench scene128_retr disagrees 0.696 [0.607, 0.775] of 125 (a neighbour's florence2, built in); the
training's own florence2 0.512 [0.493, 0.531] of 2,614 - so PLAN keeps florence2 on about half the rows and gives
the rest the image's noun tags (plan()).

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/caption_conflict.py
"""
import json
import os

import numpy as np

from pad.gen.caption_match import agrees, compare, plan, ranked_tags  # noqa: F401  (re-exported)

N = int(os.environ.get("N", "3000"))


def report(name, got, ex):
    got = [g for g in got if g is not None]
    a = np.array([g[0] for g in got])
    from pad import util
    lo, hi = util.ci(int((~a).sum()), len(a))
    print(f"{name}: {len(got)} rows, title/description subjects disagree {(~a).mean():.3f} [{lo:.3f}, {hi:.3f}]")
    if got[0][1] is not None:
        dis = [g for g in got if not g[0]]
        for k, lab in ((1, "title's subject"), (2, "description's subject")):
            print(f"  on disagreeing rows the image's tags carry the {lab}: {np.mean([g[k] for g in dis]):.3f}"
                  f"  (agreeing rows {np.mean([g[k] for g in got if g[0]]):.3f})")
    for e in ex[:6]:
        print(f"    {e}")


def main():
    from pad import db, nouns as nh
    vocab = set(nh.head()["vocab"].tolist())
    P = json.load(open("scratchpad/scene128_retr/prompts.json"))
    got, ex = [], []
    for p in P:
        title, desc = p[0].split("\n\n")[:2]
        g = compare(title, desc, None, vocab)
        got.append(g)
        if g and not g[0]:
            ex.append(f"{g[3]!r} vs {g[4]!r}")
    report("bench scene128_retr", got, ex)

    conn = db.connect()
    pool = json.load(open("scratchpad/iris_caption/ids_128_512_4.json"))
    ids = [int(i) for i in np.random.default_rng(0).choice(pool, min(N, len(pool)), replace=False)]
    cap = {m: dict(conn.execute("SELECT image_id, text FROM captions WHERE model = ? AND image_id = ANY(?)",
                                (m, ids)).fetchall()) for m in ("qwen3-vl", "florence2")}
    tags = {}
    for i, t in conn.execute("SELECT image_id, tag FROM image_tags WHERE source = ? AND image_id = ANY(?)",
                             (nh.SOURCE, ids)).fetchall():
        tags.setdefault(i, []).append(t)
    got, ex = [], []
    for i in ids:
        if i in cap["qwen3-vl"] and i in cap["florence2"]:
            g = compare(cap["qwen3-vl"][i].split("\n\n")[0], cap["florence2"][i], tags.get(i, []), vocab)
            got.append(g)
            if g and not g[0]:
                ex.append(f"{i}: {g[3]!r} vs {g[4]!r}  tags {tags.get(i, [])[:8]}")
    report("train PLAN (own florence2)", got, ex)


if __name__ == "__main__":
    main()

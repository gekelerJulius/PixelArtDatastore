"""todo/139's two no-card kill-gates: text read off the stored SigLIP2 vector
alone, scored by `bench.judged` where someone wrote the subject by looking:
`opus` (375 gt-opus + 2 gt-human live rows on 2026-10-09, no pixilart) or
`corpus` (1,000 drawn from the gated corpus, probes/corpus_subjects.py). The
judge needs the card, so the pipeline is stopped for it.

* **nouns** - the P(yes) noun head's top-k nouns as the whole text (option 1).
  Rows the head was fitted on are dropped. Not circular: the label is Opus's
  subject, not the head's teacher.
* **knn** - the `merged` caption of the nearest `merged`-captioned image that
  shares no variant group with the query (option 7, and a floor under option
  2: a decoder trained on those pairs can always learn to copy its neighbour).
  `<COS` is the same with neighbours at cos >= COS skipped as well, because an
  unproved near-copy hands the answer over.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/vector_text.py corpus
"""
import sys
from pathlib import Path

import numpy as np

from pad import bench
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
from content_ridge import load_vectors  # noqa: E402

POOL = 200_000   # merged-captioned rows in md5 order; 616k exist, 0.9 GB of fp32 is enough for a floor
COS = 0.98       # under the duplicates' p50 of 0.9898 (docs/measured/duplicates.md § 13)
STORED = ("merged", "qwen3-vl", "florence2", "wd-tagger")


def main(source="opus"):
    db = dbmod.connect()
    ids, _, truth, _, _ = bench.evalset(db, 1000, source=source)
    X, ok = load_vectors(db, ids)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    cands = {}

    h = np.load("scratchpad/content_distill.npz")
    V = [str(v) for v in h["vocab"]]
    fitted = set(np.load("scratchpad/content_distill-data.npz")["ids"].tolist())
    fresh = np.array([i not in fitted for i in ids]) & ok
    print(f"{len(ids)} rows, {ok.sum()} with a vector, {(~fresh & ok).sum()} in the head's fit (dropped for nouns)")
    # the stored vectors are unit-norm and the head was fitted on them as stored
    Z = X @ h["vlm_W"] + h["vlm_b"]
    tops = {"nouns": np.argsort(-Z, axis=1)}

    pool = db.execute(
        "SELECT c.image_id, c.text FROM captions c JOIN images i ON i.id = c.image_id"
        " WHERE c.model = 'merged' AND i.state = 'live' AND c.image_id <> ALL(?)"
        " ORDER BY md5(c.image_id::text) LIMIT ?", (list(ids), POOL)).fetchall()
    pid, ptxt = [r[0] for r in pool], [r[1] for r in pool]
    P, pok = load_vectors(db, pid)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
    # raw logits rank by base rate ("character" outranks "crossbow" on every
    # image); standardising each noun over the pool ranks by surprise instead
    Zp = P[pok][:20_000] @ h["vlm_W"] + h["vlm_b"]
    tops["nouns-z"] = np.argsort(-(Z - Zp.mean(0)) / Zp.std(0), axis=1)
    for name, top in tops.items():
        # 1 and 12 only: every text is ~1,300 judge calls on the corpus set, and
        # the lexical run already placed 3 and 5 between them (§ 14hr)
        for k in (1, 12):
            cands[f"{name} top-{k}"] = [" ".join(V[j] for j in top[r, :k]) if fresh[r] else ""
                                        for r in range(len(ids))]
    for r in range(8):
        print(f"  [{truth[r]}] raw: {cands['nouns top-12'][r]} | z: {cands['nouns-z top-12'][r]}")
    grp = {}
    for i, g in db.execute("SELECT image_id, group_id FROM membership WHERE image_id = ANY(?)",
                           (list(ids) + pid,)):
        grp.setdefault(i, set()).add(g)
    S = X @ P.T
    S[:, ~pok] = -1
    order = np.argsort(-S, axis=1)[:, :200]
    for name, cut in (("knn", 2.0), (f"knn <{COS}", COS)):
        out = []
        for r, i in enumerate(ids):
            j = next((j for j in order[r] if S[r, j] < cut
                      and not (grp.get(i, set()) & grp.get(pid[j], set()))), None)
            out.append(ptxt[j] if ok[r] and j is not None else "")
        cands[name] = out

    for m in STORED:
        got = dict(db.execute("SELECT image_id, text FROM captions WHERE model = ?"
                              " AND image_id = ANY(?)", (m, list(ids))))
        cands[m] = [got.get(i, "") for i in ids]

    # the probe's own seed: these intervals are cited
    print(bench.JUDGED_HEAD)
    with bench.card() as smi:
        for r in bench.judged(cands, truth, seed=139):
            print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))

if __name__ == "__main__":
    main(*sys.argv[1:])

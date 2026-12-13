"""The owner's taste over the student's corpus: today's pref head scored onto every corpus row, and pref128, a
second bench laid out like scene128 from 128 whole pictures the head puts at >= 4.

scene128's reals are a random gated draw, so an anneal towards the 4s and 5s can lose against them while winning
what the owner wants (docs/generation/student-data-review.md). The stored `pref_pred` is the 2026-09-22 head
on 1,632 cards over 32% of the corpus. Refitted on 8,484, it is Spearman 0.873 across 5 family-grouped folds.
pref128's rows were training rows of the trunk, seen at most about once (it is under one epoch), so a run that
anneals on the high-pref set passes PREF_HOLD=scratchpad/pref128 and never draws them again.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu .venv/bin/python probes/pref_bench.py score
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/pref_bench.py build
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

SCORES, OUT, N, CUT = "scratchpad/student/pref.npz", "scratchpad/pref128", 128, 4.0


def score():
    """-> SCORES: (ids, scores) over both corpus parts, the head fitted on every non-bulk card today."""
    from pad import db, medium, pref, suspects
    conn = db.connect()
    X, y, _, _ = pref.data(conn)
    mdl = pref.model().fit(X, y, ridgecv__sample_weight=pref.weights(y))
    text = {"text": np.asarray(medium.load(sorted(medium.models())[-1])["text"], dtype=np.float32)}
    # corpus_big's crops were deleted 2026-11-10 for disk; its rows.pkl is rebuilt with them
    ids = [r[0] for root in ("corpus", "corpus_big") if os.path.exists(f"scratchpad/student/{root}/rows.pkl")
           for r in pickle.load(open(f"scratchpad/student/{root}/rows.pkl", "rb"))]
    got, ps = [], []
    for done, part, V, _ in suspects.chunks(conn, ids, 20_000):
        if part:
            got += part
            ps.append(np.clip(mdl.predict(medium._x(text, V)), 1, 5))
        print(f"pref {done}/{len(ids)}", flush=True)
    np.savez(SCORES, ids=np.array(got), scores=np.concatenate(ps).astype(np.float32))


def build():
    """pref128 in scene128's layout. Prompts are rows()'s own text: the corpus's terciles, whole pictures only."""
    from probes import iris_caption as ic
    from probes import student as s
    z = np.load(SCORES)
    hi = set(z["ids"][z["scores"] >= CUT].tolist())
    with open(f"{s.HOLD}/real_ids.json") as fh:
        hold = set(json.load(fh))
    cr = s.corpus()
    cuts, ecuts = (np.percentile([r[3][k] for r in cr], [100 / 3, 200 / 3]) for k in (2, 3))
    pool = [r for r in cr if r[0] in hi and r[0] not in hold and r[4] is None and 128 <= max(r[1].shape[:2])]
    near = s.near_hold([r[0] for r in pool])  # neither a copy of scene128 nor of another pick
    pool = [r for r in pool if r[0] not in near]
    pick = [pool[k] for k in sorted(np.random.default_rng(0).choice(len(pool), N, replace=False))]
    reals = [(i, np.array(a), f"{c}\n\n{ic.tag(st, cuts, ecuts)}{s.size_text(a, None)}") for i, a, c, st, _ in pick]
    os.makedirs(OUT, exist_ok=True)
    Path(f"{OUT}/prompts.json").write_text(json.dumps([[c, int(a.shape[0]), int(a.shape[1])] for _, a, c in reals]))
    Path(f"{OUT}/real_ids.json").write_text(json.dumps([int(i) for i, _, _ in reals]))
    with open(f"{OUT}/data.pkl", "wb") as fh:
        pickle.dump(reals, fh)
    with open(f"{OUT}/style.pkl", "wb") as fh:
        pickle.dump({r[0]: r[3] for r in pick}, fh)
    side = [max(a.shape[:2]) for _, a, _ in reals]
    print(f"{N} of {len(pool)} whole >= {CUT} pictures, long side p25/50/75 {np.percentile(side, [25, 50, 75])}")


if __name__ == "__main__":
    {"score": score, "build": build}[sys.argv[1]]()

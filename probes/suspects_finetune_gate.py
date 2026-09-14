"""The fine-tune's kill-gate (§ 14cv): fold 0 of seed 0, the stored SigLIP2 vector
against the fine-tuned one under the same tuned LightGBM, on the same test cards.
Read-only: never writes suspect_finetune_oof.json, which a running job rewrites.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.suspects_finetune_gate
"""
import json

import numpy as np

from pad import db as dbmod
from probes import suspects_search as S

db = dbmod.connect()
ids, X, y, uni = S.load(db)
V = X[:, -S.VDIM:] / np.linalg.norm(X[:, -S.VDIM:], axis=1, keepdims=True)
tuned = json.loads(S.OOF.read_text())
train, test = next(S.folds(y, uni, 0, V))
w = lambda rows: np.where(uni[rows], tuned["uw"], 1.0)       # noqa: E731
tr = np.flatnonzero(train)
c = np.load(dbmod.STORE / "suspect_finetune_fold0.npz")
pos = {int(i): k for k, i in enumerate(c["ids"])}
tr = np.array([r for r in tr if int(ids[r]) in pos])
te = np.array([r for r in test if int(ids[r]) in pos])
print(f"fold 0: {len(tr)} train, {len(te)} test ({len(test) - len(te)} test cards not embedded)")
Xft = lambda rows: np.hstack([X[rows, :-S.VDIM], c["V"][[pos[int(ids[r])] for r in rows]]])  # noqa: E731
yt = y[te]
scores = {
    "stored lgbm tuned": S.lgbm(tuned["best"])(X[tr], y[tr], X[te], w(tr)),
    "ft lgbm tuned": S.lgbm(tuned["best"])(Xft(tr), y[tr], Xft(te), w(tr)),
}
ft = json.loads((dbmod.STORE / "suspect_finetune_oof.json").read_text())
for k in ("head", "lgbm"):
    if all(str(int(ids[r])) in ft[k] for r in te):
        scores[f"ft {k} (job)"] = np.array([ft[k][str(int(ids[r]))] for r in te])
for name, p in scores.items():
    print(f"  {name:<20} " + "  ".join(f"{k} {v:.3f}" for k, v in S.metrics(p, yt).items()))
d = S.paired(scores["ft lgbm tuned"], scores["stored lgbm tuned"], yt)
print("  ft vs stored (paired):", {k: tuple(round(x, 3) for x in v) for k, v in d.items()})

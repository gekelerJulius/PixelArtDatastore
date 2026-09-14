"""The kill-gate behind pad/medium.py's kind head (docs/measured/embedder.md § 4f).

`human_medium` labels: the nearest MEDIA name zero-shot against a multinomial
logistic on the vector, 5-fold. Those labels came mostly from the notpix queue,
so read it as "can a few dozen labels per kind separate kinds", not as a rate.

Run: taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/medium_kinds.py
"""
import sqlite3, numpy as np, sqlite_vec
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from pad import suspects, embed
from pad.attrs import MEDIA
db = sqlite3.connect("file:/home/juli/Datasets/PixelArtDatastore/library.db?mode=ro", uri=True)
db.enable_load_extension(True); sqlite_vec.load(db)
rows = db.execute("SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL AND human_medium <> 'unclear'").fetchall()
vec = suspects.vectors(db, [i for i, _ in rows])
rows = [(i, m) for i, m in rows if i in vec]
print(Counter(m for _, m in rows))
V = np.stack([vec[i] for i, _ in rows]); lab = np.array([m for _, m in rows])
kinds = [m for m in MEDIA if m != "unclear"]
T = embed.query_text([f"a {k}" if k != "pixel art" else "pixel art" for k in kinds])
zs = np.array(kinds)[(V @ T.T).argmax(1)]
print(f"zero-shot argmax over MEDIA names: acc {np.mean(zs == lab):.3f}, balanced {balanced_accuracy_score(lab, zs):.3f}")
big = [k for k, n in Counter(lab).items() if n >= 30]
m = np.isin(lab, big)
p = cross_val_predict(LogisticRegression(C=1.0, max_iter=3000), V[m], lab[m], cv=StratifiedKFold(5, shuffle=True, random_state=0))
print(f"multinomial on vector, classes with >=30 ({big}): acc {np.mean(p == lab[m]):.3f}, balanced {balanced_accuracy_score(lab[m], p):.3f}")
print("rows=truth, cols=pred", big); print(confusion_matrix(lab[m], p, labels=big))
print(f"zero-shot on the same subset: balanced {balanced_accuracy_score(lab[m], zs[m]):.3f}")

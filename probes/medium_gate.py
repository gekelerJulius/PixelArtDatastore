"""The kill-gate behind pad/medium.py's binary head (docs/measured/embedder.md § 4f).

Non-circular labels only: the suspects decks' keeps against their `p` answers,
whose cards were drawn without looking at notpix. Zero-shot notpix against a
logistic and LightGBM over the vector and the 24 prompt cosines, with family
folds and with each big source held out whole.

Run: taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/medium_gate.py
"""
import sqlite3, json, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from pad import suspects, notpix, embed
db = sqlite3.connect("file:/home/juli/Datasets/PixelArtDatastore/library.db?mode=ro", uri=True)
import sqlite_vec; db.enable_load_extension(True); sqlite_vec.load(db)
db.row_factory = sqlite3.Row
q = lambda s, *a: db.execute(s, a).fetchall()

DECK = "('reject_suspect','reject_suspect:holdout','reject_suspect:again')"
npx = {r[0] for r in q("SELECT image_id FROM verdicts WHERE model LIKE 'reject_suspect%:notpix'")}
keep = {r[0] for r in q(f"SELECT image_id FROM verdicts WHERE model IN {DECK} GROUP BY image_id HAVING min(ok)=1")}
# prevalence among uniform cards
uni = {r[0] for r in q("SELECT image_id FROM image_probes WHERE (attr LIKE 'reject_suspect%' OR attr LIKE 'certify:%') AND json_extract(value,'$.stratum') LIKE '%:random'")}
ans = {r[0]: r[1] for r in q(f"SELECT image_id, min(ok) FROM verdicts WHERE model IN {DECK} GROUP BY image_id")}
u = [i for i in uni if i in ans]
print(f"uniform answered {len(u)}: notpix-flagged {sum(i in npx for i in u)}, kept {sum(ans[i]==1 for i in u)}, rejected {sum(ans[i]==0 for i in u)}")

# set A: suspects deck, non-circular; rejects dropped (p is only offered on keep)
ids = sorted((keep - npx) | npx)
y = np.array([i in npx for i in ids], int)
vec = suspects.vectors(db, ids)
src = {r[0]: dict(r) for r in q(f"SELECT id, source, shape_sha, pixel_scale, n_colors, true_colors, was_lossy, native_w, native_h, width, height, alpha_ratio, s.notpix, s.aa, s.dither, s.entropy, s.edge_density, s.noise FROM images i LEFT JOIN stats s ON s.image_id=i.id WHERE id IN ({','.join(map(str, ids))})")}
ids = [i for i in ids if i in vec and i in src]
y = np.array([i in npx for i in ids], int)
V = np.stack([vec[i] for i in ids])
pos, neg = embed.query_text(notpix.PIXEL), embed.query_text(notpix.NOT_PIXEL)
P, N = V @ pos.T, V @ neg.T
zs = N.max(1) - P.max(1)
SC = ["pixel_scale", "n_colors", "true_colors", "was_lossy", "native_w", "native_h", "width", "height", "alpha_ratio", "aa", "dither", "entropy", "edge_density", "noise"]
S = np.array([[np.nan if src[i][k] is None else float(src[i][k]) for k in SC] for i in ids])
S = np.column_stack([S, np.log10(np.maximum(S[:, 2], 1)), np.log10(np.maximum(S[:, 4] * S[:, 5], 1))])
print(f"set A: {len(ids)} cards, {y.sum()} not pixel art")
print("per source:", {s: (sum(1 for i, t in zip(ids, y) if src[i]['source'] == s and t), sum(1 for i in ids if src[i]['source'] == s)) for s in sorted({src[i]['source'] for i in ids})})

def cv(make, X, groups, name, seeds=(0, 1, 2)):
    aucs = []
    for sd in seeds:
        oof = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(X, y, groups):
            m = make().fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    # bootstrap CI on last oof
    rng = np.random.default_rng(0); bs = []
    for _ in range(500):
        k = rng.integers(0, len(y), len(y))
        if y[k].min() != y[k].max(): bs.append(roc_auc_score(y[k], oof[k]))
    print(f"  {name:40s} AUC {np.mean(aucs):.4f} (seeds {min(aucs):.4f}-{max(aucs):.4f}, boot95 {np.quantile(bs,.025):.4f}-{np.quantile(bs,.975):.4f})")
    return oof

fam = np.array([src[i]["shape_sha"] or str(i) for i in ids])
print(f"  {'zero-shot notpix (recomputed)':40s} AUC {roc_auc_score(y, zs):.4f}")
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
gb = lambda: lgb.LGBMClassifier(**{k: v for k, v in suspects.LGBM.items()})
for gname, g in (("family folds", fam),):
    print(gname)
    cv(lr, V, g, "logistic on vector")
    cv(lr, np.column_stack([V, zs]), g, "logistic on vector + zs")
    cv(gb, np.column_stack([zs, P, N, S]), g, "lgbm on zs + 24 prompt cos + scalars")
    cv(gb, np.column_stack([zs, P, N, S, V]), g, "lgbm on all (suspects-style)")
    cv(lr, np.column_stack([P, N]), g, "logistic on 24 prompt cos")
# leave-source-out: train on everything else, score one source
print("leave-one-source-out (sources with >=20 negatives):")
srcs = np.array([src[i]["source"] for i in ids])
for s in sorted(set(srcs)):
    te = srcs == s
    if y[te].sum() < 20 or (1 - y[te]).sum() < 20: continue
    X = np.column_stack([V, zs])
    m = lr().fit(X[~te], y[~te]); p = m.predict_proba(X[te])[:, 1]
    X2 = np.column_stack([zs, P, N, S, V]); m2 = gb().fit(X2[~te], y[~te]); p2 = m2.predict_proba(X2[te])[:, 1]
    print(f"  {s:25s} n={te.sum():5d} neg={y[te].sum():4d}  zero-shot {roc_auc_score(y[te], zs[te]):.4f}  logistic {roc_auc_score(y[te], p):.4f}  lgbm-all {roc_auc_score(y[te], p2):.4f}")
print("leave-one-source-out, no scalars:")
for s in sorted(set(srcs)):
    te = srcs == s
    if y[te].sum() < 20 or (1 - y[te]).sum() < 20: continue
    X3 = np.column_stack([P, N, V]); m3 = gb().fit(X3[~te], y[~te]); p3 = m3.predict_proba(X3[te])[:, 1]
    X4 = np.column_stack([P, N]); m4 = lr().fit(X4[~te], y[~te]); p4 = m4.predict_proba(X4[te])[:, 1]
    print(f"  {s:25s} lgbm prompts+vector {roc_auc_score(y[te], p3):.4f}  logistic prompts {roc_auc_score(y[te], p4):.4f}")

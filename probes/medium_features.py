"""Which features the medium heads should read (docs/measured/embedder.md § 4g).

On the 2026-09-14 labels, four feature sets against each other:
  c24   notpix's 24 prompt cosines + vector   (v1)
  c100  ~100 prompt cosines from MEDIA_MEANS + notpix's + vector
  +s    either, plus the scalars clean / stats / aa / dither / sheet already wrote
Binary: LightGBM AUC, family folds x3 seeds and each big source held out.
Kind: balanced accuracy, logistic (v1's head) and LightGBM, family folds x3 seeds.
Differences against c24 get a paired bootstrap 95% interval, so a null is bounded.

Note a logistic over V can already form any cosine with V, so extra prompts can
only help the trees; the scalars are the one new information either head sees.

Run: taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/medium_features.py
"""
import re, sqlite3, numpy as np, sqlite_vec, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from pad import medium, suspects, notpix, embed, outliers
from pad.attrs import MEDIA_MEANS

db = sqlite3.connect("file:/home/juli/Datasets/PixelArtDatastore/library.db?mode=ro", uri=True)
db.enable_load_extension(True); sqlite_vec.load(db)
db.row_factory = sqlite3.Row

EXTRA = [
    "a pixel art character sprite on a transparent background", "a pixel art icon",
    "a pixel art animation frame", "an isometric pixel art building", "a 16-bit game screenshot",
    "a pixel art portrait", "a 1-bit pixel art drawing", "a dithered pixel art gradient",
    "a pixel art font", "a mockup of a retro video game level",
    "an oil painting", "a watercolour painting", "a fantasy concept art illustration",
    "an AI-generated image in a pixel style", "a blurry upscaled low resolution image",
    "a flat vector illustration", "an emoji", "a mobile game icon", "a cartoon with thick outlines",
    "an ink drawing", "a doodle on lined paper", "a hand-drawn map",
    "a Blender viewport with a wireframe mesh", "a low-poly 3D model", "a voxel model",
    "a plain white clay render", "a photo of a painted miniature", "a photo of a drawing on paper",
    "a screenshot of a Unity editor", "a screenshot of a first-person shooter",
    "a game HUD with health bars", "a screenshot of a tweet", "a node graph editor",
    "a spreadsheet", "a terminal window with text", "a meme with a caption",
]
means = []
for k, (one, ex) in MEDIA_MEANS.items():
    if k == "unclear":
        continue
    means += [k, one] + [p.strip() for p in re.split(r",|\(|\)", ex) if len(p.strip()) > 3]
PROMPTS = list(dict.fromkeys(notpix.PIXEL + notpix.NOT_PIXEL + means + EXTRA))
print(f"{len(PROMPTS)} prompts")

lab = medium.labels(db)
vec = suspects.vectors(db, list(lab))
ids = [i for i in sorted(lab) if i in vec]
V = np.stack([vec[i] for i in ids]).astype(np.float32)
y = np.array([lab[i][0] for i in ids]); kind = np.array([lab[i][1] or "" for i in ids])

ax = {k: v[0] for k, v in outliers.AXES.items()}
ax.update({k: f"i.{k}" for k in ("pixel_scale", "native_w", "native_h", "true_colors", "was_lossy",
                                  "alpha_ratio", "width", "height", "n_colors", "sheet", "has_alpha")})
ax.update({k: f"s.{k}" for k in ("aa", "dither", "noise", "entropy", "edge_density")})
ax.update({"gif": "i.format = 'GIF'", "jpeg": "i.format = 'JPEG'",
           "log_area": "log(i.width * i.height)", "aspect": "1.0 * i.width / i.height",
           "native_log_area": "log(i.native_w * i.native_h)"})
names = list(ax)
rows = {r[0]: r for r in db.execute(
    "SELECT i.id, " + ", ".join(f"{e} AS {k}" for k, e in ax.items()) +
    f" FROM images i LEFT JOIN stats s ON s.image_id = i.id WHERE i.id IN ({','.join(map(str, ids))})")}
S = np.array([[np.nan if i not in rows or rows[i][k] is None else float(rows[i][k]) for k in names]
              for i in ids])
print(f"{len(ids)} labelled, {int((y == 0).sum())} not pixel art, {len(names)} scalars,"
      f" {np.isnan(S).all(1).sum()} with none (retired)")

C24 = V @ np.vstack([embed.query_text(notpix.PIXEL), embed.query_text(notpix.NOT_PIXEL)]).T
C100 = V @ embed.query_text(PROMPTS).T
SETS = {"c24": np.hstack([C24, V]), "c100": np.hstack([C100, V]),
        "c24+s": np.hstack([C24, V, S]), "c100+s": np.hstack([C100, V, S]),
        "c100+s, no vector": np.hstack([C100, S])}
fam = dict(db.execute("SELECT id, shape_sha FROM images WHERE shape_sha <> ''"))
src = dict(db.execute("SELECT id, source FROM images"))
g = np.array([fam.get(i) or str(i) for i in ids]); s = np.array([src.get(i, "") for i in ids])


def oof(make, X, t, groups, seed, proba):
    out = np.zeros(len(t)) if proba else np.empty(len(t), object)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, t, groups):
        m = make().fit(X[tr], t[tr])
        out[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
    return out


def ci(metric, a, b, n):
    rng = np.random.default_rng(1); d = []
    for _ in range(400):
        k = rng.integers(0, n, n)
        try:
            d.append(metric(k, a) - metric(k, b))
        except ValueError:
            pass
    return np.quantile(d, [.025, .975])


gb = lambda: lgb.LGBMClassifier(**suspects.LGBM)
gbk = lambda: lgb.LGBMClassifier(**{**suspects.LGBM, "class_weight": "balanced"})
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
nan0 = lambda X: np.nan_to_num(X, nan=0.0)   # logistic only; after scaling, 0 is below-median-ish, fine for 149 rows

print("\nP(pixel art), LightGBM")
base = {}
for name, X in SETS.items():
    runs = [oof(gb, X, y, g, sd, True) for sd in (0, 1, 2)]
    a = [roc_auc_score(y, r) for r in runs]
    line = f"  {name:18s} family folds AUC {np.mean(a):.4f} ({min(a):.4f}-{max(a):.4f})"
    if name == "c24":
        base["fam"] = runs[0]
    else:
        lo, hi = ci(lambda k, o: roc_auc_score(y[k], o[k]), runs[0], base["fam"], len(y))
        line += f"  diff vs c24 [{lo:+.4f}, {hi:+.4f}]"
    print(line, flush=True)
    for src_name in sorted(set(s)):
        te = s == src_name
        if min(y[te].sum(), (1 - y[te]).sum()) < 20 or te.all():
            continue
        p = gb().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        print(f"      {src_name:24s} held out AUC {roc_auc_score(y[te], p):.4f}", flush=True)

print("\nkind | not pixel art")
rk = np.isin(kind, [k for k in set(kind) if k not in ("", medium.PIXEL)])
Kt, Kg = kind[rk], g[rk]
print(f"  {rk.sum()} rows: " + ", ".join(f"{k} {int((Kt == k).sum())}" for k in sorted(set(Kt))))
kbase = {}
for head, make, prep in (("logistic", lr, nan0), ("lightgbm", gbk, lambda X: X)):
    for name, X in SETS.items():
        Xk = prep(X[rk])
        runs = [oof(make, Xk, Kt, Kg, sd, False) for sd in (0, 1, 2)]
        b = [balanced_accuracy_score(Kt, r) for r in runs]
        line = f"  {head:9s} {name:18s} balanced {np.mean(b):.3f} ({min(b):.3f}-{max(b):.3f})"
        if head == "logistic" and name == "c24":
            kbase = runs[0]
        else:
            lo, hi = ci(lambda k, o: balanced_accuracy_score(Kt[k], o[k]), runs[0], kbase, len(Kt))
            line += f"  diff vs logistic c24 [{lo:+.3f}, {hi:+.3f}]"
        print(line, flush=True)
        r = runs[0]
        print("      " + ", ".join(f"{k[:12]} {int(((Kt == k) & (r == k)).sum())}/{int((Kt == k).sum())}"
                                  for k in sorted(set(Kt))), flush=True)

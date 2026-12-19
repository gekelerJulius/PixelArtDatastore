"""Entry 118: does a frozen backbone say "same object" for the owner's joined
pairs (pieces a cut split that a join put back) more than for correctly separate
neighbours on right student cards? Per arm: AUC of the two pieces' mean-pooled
feature cosine, 5-fold CV AUC with geometry (size ratio, contact share), and
a learned pair readout (a*b, |a-b| in 32 PCA dims): a hat and
its wearer need not look alike to belong together, so a backbone that parts
objects finely can still carry the parent relation without the cosine showing
it. Folds split by image, since pairs of one image share its features. Arms are `models/backbones.py`; `models/fetch.sh` first.

    taskset -c 8-19 env -u PYTHONPATH PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/backbones.py [arm substring ...]
"""
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models import backbones
from pad import bg, objects, db as dbm


def geometry(lab, a, b):
    A, B = lab == a, lab == b
    if A.sum() > B.sum():
        A, B = B, A
    edge = A & ~ndimage.binary_erosion(A)
    return A.sum() / B.sum(), (ndimage.distance_transform_edt(~B)[edge] <= 1.5).mean()


def pairs(db):
    """(image_id, labels, a, b, y): y=1 a piece the join merged into the largest
    of its group, y=0 two touching pieces (within 3 px) on a right card."""
    D, out = objects._dir(), []
    for f in (D / "fixed").glob("*.png"):
        i, o = int(f.stem), D / f"{f.stem}.png"
        if not o.exists():
            continue
        orig, fix = (np.asarray(Image.open(p)).astype(np.int64) for p in (o, f))
        if orig.shape != fix.shape:
            continue
        for k in np.unique(fix)[1:]:
            ps = [p for p in np.unique(orig[fix == k]) if p and (fix[orig == p] == k).mean() > .5]
            if len(ps) > 1:
                big = max(ps, key=lambda p: (orig == p).sum())
                out += [(i, orig, p, big, 1) for p in ps if p != big]
    rights = db.execute(
        "SELECT c.image_id FROM image_facts c WHERE c.attr='obj:card' AND pad_json(c.value)->>'source'='student'"
        " AND (SELECT a.value FROM answers a WHERE a.image_id=c.image_id AND a.task='f:obj'"
        " ORDER BY a.at DESC LIMIT 1)='right' ORDER BY random() LIMIT 400").fetchall()
    for (i,) in rights:
        o = D / f"{i}.png"
        if not o.exists() or (D / "fixed" / f"{i}.png").exists():
            continue
        lab = np.asarray(Image.open(o)).astype(np.int64)
        ks = np.unique(lab)[1:]
        if not 2 <= len(ks) <= 40:
            continue
        for a in ks:
            for b in np.unique(lab[ndimage.binary_dilation(lab == a, iterations=3)])[1:]:
                if b > a:
                    out.append((i, lab, a, b, 0))
    return out


def pool(g, lab, k):
    w = F.interpolate(torch.from_numpy((lab == k).astype(np.float32))[None, None], size=g.shape[1:], mode="area")[0, 0]
    if w.sum() < 1e-3:   # a piece smaller than a cell: the cell at its centre
        cy, cx = ndimage.center_of_mass(lab == k)
        w = torch.zeros(g.shape[1:])
        w[int(cy * g.shape[1] / lab.shape[0]), int(cx * g.shape[2] / lab.shape[1])] = 1
    return (g * w).sum((1, 2)) / w.sum()


def main():
    torch.manual_seed(0)
    db = dbm.connect()
    db.execute("SELECT setseed(0.118)")
    ps = pairs(db)
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)",
                            (list({p[0] for p in ps}),)).fetchall())
    y = np.array([p[4] for p in ps])
    geo = np.array([geometry(p[1], p[2], p[3]) for p in ps])
    groups = np.array([p[0] for p in ps])
    cv = lambda X, m=None: roc_auc_score(y, cross_val_predict(
        m or LogisticRegression(max_iter=2000), X, y, cv=GroupKFold(5), groups=groups, method="predict_proba")[:, 1])
    print(f"{y.sum()} joined pairs, {(1 - y).sum()} separate neighbours, {len(paths)} images", flush=True)
    print(f"geometry alone: CV AUC {cv(geo):.3f}", flush=True)
    names = [n for n in backbones.ARMS if not sys.argv[1:] or any(a in n for a in sys.argv[1:])]
    for name in names:
        f, fm, t = backbones.load(name), {}, time.time()
        with torch.no_grad():
            for n, i in enumerate(paths):
                fm[i] = f(bg.model_x(paths[i], 512)[None])[0]
                if n % 100 == 0:
                    print(f"  {name}: {n}/{len(paths)}", flush=True)
        rate = (time.time() - t) / len(paths)
        A = torch.stack([pool(fm[i], lab, a) for i, lab, a, b, _ in ps])
        B = torch.stack([pool(fm[i], lab, b) for i, lab, a, b, _ in ps])
        cos = F.cosine_similarity(A, B).numpy()
        # 32 dims and C=0.1: ~500 pairs against 1-2k feature dims
        pair = make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=0.1, max_iter=2000))
        learned = cv(np.c_[(A * B).numpy(), (A - B).abs().numpy()], pair)
        print(f"{name}: cosine AUC {roc_auc_score(y, cos):.3f}, with geometry CV AUC {cv(np.c_[cos, geo]):.3f}"
              f", learned pair CV AUC {learned:.3f}, {rate:.2f} s/img on CPU", flush=True)
        del f, fm


if __name__ == "__main__":
    main()

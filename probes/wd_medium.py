"""Does an outside model's "pixel art" agree with the medium labels? (TODO entry 100)

No published model sorts pixel art from not (2026-09-29 search); the nearest
is a Danbooru tagger's `pixel_art` tag, and WD EVA02-L v3 is already
`caption.tagger`. Every answered `medium:card` image and every `reask:medium`
image is tagged at FLOOR, which keeps the "pixel art" probability the pipeline's
0.35 threshold throws away. Not circular: the tagger never saw these labels,
and the tag is Danbooru's, not ours.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/wd_medium.py
    .venv/bin/python probes/wd_medium.py --read

The read: AUC of the tag against the folded label (borderline left out) per
card stratum with a 95% bootstrap interval; the tag's median per answer; and on
the re-asks that flipped between pixel art and not, how often the tag sides
with the newer answer.
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium as M  # noqa: E402

OUT = "probes/wd_medium.npz"
FLOOR = 0.001        # under it the tag reads 0; a full sort of 10k tags per image otherwise
# WD v3's selected_tags.csv has no `pixel_art` at all (2026-09-29): the first
# run's "pixel art" column is 0.0 on all 4,260 images, and `pixelated` is the
# nearest tag it has. The column stays so the saved matrix keeps its shape.
TAGS = ("pixel art", "pixelated", "oekaki", "dithering")
SEED, BOOT = 100, 2000


def ids(db):
    return [i for i, in db.execute(
        "SELECT DISTINCT i.id FROM images i JOIN image_facts p ON p.image_id = i.id"
        " WHERE i.clean_path IS NOT NULL AND ((p.attr = ? AND i.human_medium IS NOT NULL)"
        "  OR p.attr IN ('reask:medium', 'withdrawn:reask:medium')) ORDER BY 1", (M.CARD,))]


def main():
    from pad import caption
    db = dbmod.connect()
    todo = ids(db)
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (todo,)))
    order = []

    def images():
        for i in todo:
            im = caption.prepare(paths[i])
            if im is not None:
                order.append(i)
                yield im
    rows, t0 = [], time.time()
    for k, (_, sc) in enumerate(caption.tagger(images(), thresh=FLOOR, scores=True)):
        rows.append([sc.get(t, 0.0) for t in TAGS])
        if k % 250 == 0:
            print(f"  {k:,}/{len(todo):,} ({k / max(1e-9, time.time() - t0):.1f} img/s)", flush=True)
    np.savez(OUT, ids=np.array(order), tags=np.array(TAGS), s=np.array(rows))
    print(f"{len(order):,} tagged -> {OUT}")


def _auc(y, s, rng):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, s)
    b = []
    for _ in range(BOOT):
        k = rng.integers(0, len(y), len(y))
        if 0 < y[k].sum() < len(k):
            b.append(roc_auc_score(y[k], s[k]))
    return a, *np.percentile(b, [2.5, 97.5])


def read(tag):
    import json
    db = dbmod.connect()
    z = np.load(OUT)
    wd = dict(zip(z["ids"].tolist(), z["s"][:, TAGS.index(tag)]))
    print(f"\n== {tag}")
    hm = dict(db.execute("SELECT id, human_medium FROM images WHERE id = ANY(?)", (list(wd),)))
    strat = {}
    for i, v in db.execute("SELECT image_id, value FROM image_facts WHERE attr = ?"
                           " AND image_id = ANY(?)", (M.CARD, list(wd))):
        strat[i] = json.loads(v)["stratum"].rsplit(":", 1)[-1]
    rng = np.random.default_rng(SEED)
    print(f"{len(wd):,} tagged; '{tag}' tag median by current answer:")
    for v in (M.TRUE, M.PIXEL, M.BORDER, M.NOTPIX):
        s = [wd[i] for i in wd if hm.get(i) is not None and M.fold(hm[i]) == M.fold(v)
             and (hm[i] == M.TRUE) == (v == M.TRUE)]
        if s:
            print(f"  {v:15} n={len(s):5}  median {np.median(s):.3f}  >=0.35 {np.mean(np.array(s) >= 0.35):.3f}")
    groups = {"all cards": [i for i in strat]} | {
        g: [i for i in strat if strat[i] == g] for g in ("random", "gate", "pixel", "margin")}
    for g, members in groups.items():
        m = [i for i in members if hm.get(i) and M.fold(hm[i]) != M.BORDER]
        y = np.array([M.fold(hm[i]) == M.PIXEL for i in m])
        s = np.array([wd[i] for i in m])
        if 0 < y.sum() < len(y):
            a, lo, hi = _auc(y, s, rng)
            print(f"  AUC {g:10} n={len(m):5} ({int(y.sum())} pixel art)  {a:.3f} [{lo:.3f}, {hi:.3f}]")
    # the flips: first and newest folded answer of each re-asked image
    log = {}
    for i, v in db.execute("SELECT image_id, value FROM answers WHERE task = 'medium'"
                           " AND image_id = ANY(?) ORDER BY at, id", (list(wd),)):
        log.setdefault(i, []).append(M.fold(v))
    band = dict(db.execute("SELECT image_id, value FROM image_facts WHERE attr = 'reask:medium'"))
    print("re-asks that flipped between pixel art and not, tag at 0.35 / tag's AUC on newest:")
    for b in ("ranked", "audit", "uniform", None):
        f = [(i, a[0], a[-1]) for i, a in log.items() if len(a) > 1 and i in band
             and (b is None or band[i] == b) and {a[0], a[-1]} == {M.PIXEL, M.NOTPIX}]
        if not f:
            continue
        side = sum((wd[i] >= 0.35) == (new == M.PIXEL) for i, _, new in f)
        y = np.array([new == M.PIXEL for _, _, new in f])
        s = np.array([wd[i] for i, _, _ in f])
        auc = f"{_auc(y, s, rng)[0]:.3f}" if 0 < y.sum() < len(y) else "-"
        print(f"  {b or 'every band':10} {len(f):3} flips ({int(y.sum())} to pixel art):"
              f" tag sides with the new answer {side}/{len(f)}, AUC {auc}")


if __name__ == "__main__":
    if "--read" in sys.argv:
        for t in TAGS[1:]:
            read(t)
    else:
        main()

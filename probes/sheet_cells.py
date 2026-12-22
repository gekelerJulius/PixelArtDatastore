"""TODO entry 95: does each model read a sheet or a GIF montage as well whole
as it reads the cells it is made of?

Nothing is written to the store's tables. Everything lands in STORE/sheet_ab/:
the sample and its cut cells, one json per (model, arm) with the wall time it
took, and `siglip.npz`. `deck` then writes `deck.csv`, which /ab reads.

    sample  - 150 sheets and 150 montages, 50 per cell-count stratum (4 /
              5-16 / >16), and their cells cut to PNGs. Sheets are re-cut by
              the same geometry `clean` judged them with; a montage by its
              recorded rows x cols.
    torch   - SigLIP2, wd-tagger and Florence-2, whole and per cell.
    llm     - qwen3-vl via llama-swap, whole and per cell, then the per-cell
              captions of both describers merged into one by the same model.
    heads   - SigLIP2: medium's P(pixel) and the reject gate's AUC on the whole
              vector vs the cells (mean vector, one random cell, every cell
              as its own artwork), over the labelled items.
    deck    - one blind card per item, three A/B rows (wd, florence, qwen).
    score   - the win rates, once /ab has answers.

`torch` and `llm` are separate processes: caption._load keeps wd-tagger and
Florence-2 resident (7.9 GB) for the life of the process, and llama-swap then
cannot fit qwen3-vl beside them - it answered 500 to the first request.

    ./gpu-job.sh sheet-cells sh -c 'P="env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.sheet_cells";
        $P sample torch && $P llm && $P heads && $P deck'
"""
import json
import random
import sys
import time

import numpy as np
from PIL import Image

from pad import db as dbmod, groups

OUT = dbmod.STORE / "sheet_ab"
N = 50                      # per stratum, per kind
STRATA = {"a": (1, 4), "b": (5, 16), "c": (17, 10_000)}
SEED = 95
WD_THRESH = 0.35            # caption.tagger's own
# The merge's context: a >16 sheet averages 52 cells of ~90-word Florence
# captions, so the merge reads at most MERGE_CAP of them, evenly spaced, first
# and last in, the way clean.montage samples frames. And two in flight, not
# attrs.PARALLEL: qwen3-vl is `-c 12288 --kv-unified`, one cache shared by all
# six slots, and six ~4.7k-token merges at once answered "Context size has been
# exceeded" as a 500.
# ponytail: a sampled merge; a two-level merge if the >16 stratum loses on it.
MERGE_CAP = 24
MERGE_WORKERS = 2


def _p(name):
    return OUT / name


def _load(name, default=None):
    f = _p(name)
    return json.loads(f.read_text()) if f.exists() else default


def _save(name, obj):
    _p(name).write_text(json.dumps(obj))


def _blank(a):
    """An empty sheet slot: nothing drawn, or one flat colour. Visible pixels
    only - the grey placeholder squares of an RPG Maker sheet carry junk RGB
    under alpha 0, and counted as colours they made every one a 'sprite'."""
    seen = a[a[..., 3] > 0]
    return len(seen) == 0 or len(np.unique(seen, axis=0)) < 2


def _bands(a, source, rows, cols):
    g = groups.geometry(a, source)
    if not isinstance(g, tuple):          # WEAK: split took it on the vector
        g = groups._grid(a, groups._bg_mask(a))
    if g and len(g[0]) == rows and len(g[1]) == cols:
        return g
    return None


def cut(item):
    """Cell PNG paths for one item, in reading order, blanks dropped."""
    a = np.asarray(Image.open(item["path"]).convert("RGBA"))
    g = item["grid"]
    if item["kind"] == "gif":
        h, w = a.shape[0] // g["rows"], a.shape[1] // g["cols"]
        boxes = [(r * h, (r + 1) * h, c * w, (c + 1) * w)
                 for r, c in (divmod(i, g["cols"]) for i in range(g["cells"]))]
    else:
        b = _bands(a, item["source"], g["rows"], g["cols"])
        if b is None:
            return None
        boxes = [(r0, r1, c0, c1) for r0, r1 in b[0] for c0, c1 in b[1]]
    d = OUT / "cells" / str(item["id"])
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for k, (r0, r1, c0, c1) in enumerate(boxes):
        c = a[r0:r1, c0:c1]
        if c.size and not _blank(c):
            f = d / f"{k:03d}.png"
            Image.fromarray(c).save(f)
            out.append(str(f))
    return out


def sample(db):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = db.execute(
        "SELECT i.id, i.sheet, i.source, i.clean_path, m.meta->'grid' AS grid,"
        " jsonb_exists(m.meta->'grid', 'cells') AS gif"
        " FROM images i JOIN image_side m ON m.image_id = i.id"
        " WHERE i.sheet > 0 AND i.state = 'live' AND i.clean_path IS NOT NULL"
        " AND jsonb_exists(m.meta, 'grid')").fetchall()
    rng = random.Random(SEED)
    items, lost = [], 0
    for kind in ("sheet", "gif"):
        for s, (lo, hi) in STRATA.items():
            pool = sorted((r for r in rows if (r["gif"] == (kind == "gif"))
                           and lo <= r["sheet"] <= hi), key=lambda r: r["id"])
            rng.shuffle(pool)
            got = 0
            for r in pool:
                g = r["grid"] if isinstance(r["grid"], dict) else json.loads(r["grid"])
                it = {"id": r["id"], "kind": kind, "stratum": s, "source": r["source"],
                      "path": r["clean_path"], "grid": g}
                try:
                    cells = cut(it)
                except Exception as e:
                    print("cut failed", r["id"], e)
                    cells = None
                if not cells or len(cells) < 2:
                    lost += 1
                    continue
                it["cells"] = cells
                items.append(it)
                got += 1
                if got == N:
                    break
            print(f"{kind} {s}: {got} items, pool {len(pool)}", flush=True)
    _save("sample.json", items)
    n = sum(len(i["cells"]) for i in items)
    print(f"{len(items)} items, {n} cells ({n / len(items):.1f} each), "
          f"{lost} skipped for a grid that did not re-derive or <2 drawn cells")


def _arms(items):
    whole = [i["path"] for i in items]
    cells = [c for i in items for c in i["cells"]]
    return whole, cells


def _timed(name, fn, paths):
    """Run fn over paths, save {path: out} and the seconds it took."""
    have = _load(f"{name}.json")
    if have:
        print(f"{name}: done already ({have['sec']:.0f}s)")
        return have
    t = time.time()
    out = list(fn(paths))
    rec = {"sec": time.time() - t, "n": len(paths), "out": dict(zip(paths, out))}
    _save(f"{name}.json", rec)
    print(f"{name}: {len(paths)} in {rec['sec']:.0f}s "
          f"({len(paths) / rec['sec']:.1f}/s)", flush=True)
    return rec


def torch_arms(items):
    from pad import caption, embed

    whole, cells = _arms(items)

    def prep(paths):
        return [caption.prepare(p) for p in paths]

    if not _p("siglip.npz").exists():
        t = time.time()
        vw = embed.images(whole)
        tw = time.time() - t
        t = time.time()
        vc = embed.images(cells)
        tc = time.time() - t
        np.savez(_p("siglip.npz"), whole=vw, cells=vc, tw=tw, tc=tc)
        print(f"siglip: whole {tw:.0f}s, cells {tc:.0f}s", flush=True)
    embed.free_vram()

    tag = lambda ps: caption.tagger(prep(ps), thresh=WD_THRESH, scores=True)  # noqa: E731
    _timed("wd-whole", tag, whole)
    _timed("wd-cells", tag, cells)
    flo = lambda ps: caption.florence(prep(ps))  # noqa: E731
    _timed("florence-whole", flo, whole)
    _timed("florence-cells", flo, cells)


MERGE = """Below are captions of the {n} separate {what} that make up one image,
written one {unit} at a time, in reading order{sampled}. Write ONE caption for the
whole image, in the same style and at about the length of a single caption
below. Say what the image as a whole depicts. Use only what the captions say:
do not add a subject, colour or detail none of them names. Answer with the
caption alone.

{caps}"""


def merge_prompt(item, caps):
    uniq = list(dict.fromkeys(c.strip() for c in caps if c.strip()))
    sampled = ""
    if len(uniq) > MERGE_CAP:
        uniq = [uniq[i] for i in np.linspace(0, len(uniq) - 1, MERGE_CAP).round().astype(int)]
        sampled = f" ({MERGE_CAP} of them, evenly spaced)"
    gif = item["kind"] == "gif"
    return MERGE.format(
        n=len(item["cells"]), what="frames of one animation" if gif else "cells of one sprite sheet",
        unit="frame" if gif else "cell", sampled=sampled,
        caps="\n".join(f"- {c}" for c in uniq))


def llm_arms(items):
    from pad import attrs, caption, util

    whole, cells = _arms(items)

    def vlm(paths):
        return caption.llamaswap(caption.prepare(p) for p in paths)

    _timed("qwen-whole", vlm, whole)
    _timed("qwen-cells", vlm, cells)
    for m in ("florence", "qwen"):
        name = f"{m}-merged.json"
        if _p(name).exists():
            continue
        per = _load(f"{m}-cells.json")["out"]
        prompts = [merge_prompt(i, [per[c] for c in i["cells"]]) for i in items]
        t = time.time()
        out = list(util.tmap(lambda p: attrs.ask(p, schema=None, max_tokens=300),
                             prompts, MERGE_WORKERS))
        _save(name, {"sec": time.time() - t, "out": {str(i["id"]): o.strip()
                                                     for i, o in zip(items, out)}})
        print(f"{m} merge: {time.time() - t:.0f}s", flush=True)
    attrs.unload()


def wd_union(item, per):
    best = {}
    for c in item["cells"]:
        for t, p in per[c][1].items():
            best[t] = max(best.get(t, 0), p)
    return ", ".join(sorted(best, key=lambda t: -best[t])) or "no confident tags"


def texts(items):
    """{id: {model: (whole text, cells text)}}"""
    wd_w, wd_c = _load("wd-whole.json")["out"], _load("wd-cells.json")["out"]
    fl_w, fl_m = _load("florence-whole.json")["out"], _load("florence-merged.json")["out"]
    qw_w, qw_m = _load("qwen-whole.json")["out"], _load("qwen-merged.json")["out"]
    return {i["id"]: {"wd": (wd_w[i["path"]][0], wd_union(i, wd_c)),
                      "florence": (fl_w[i["path"]], fl_m[str(i["id"])]),
                      "qwen": (qw_w[i["path"]], qw_m[str(i["id"])])} for i in items}


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if 0 < sum(y) < len(y) else float("nan")


def _boot(y, a, b, n=2000, seed=0, g=None):
    """Paired bootstrap of AUC(b) - AUC(a): (point, lo, hi).

    `g` resamples by group instead of by row: a GIF's frames share its label
    and are not independent draws, so a frame-level AUC resampled per frame
    would claim an interval several times too narrow.
    """
    y, a, b = map(np.asarray, (y, a, b))
    rng = np.random.default_rng(seed)
    if g is None:
        g = np.arange(len(y))
    rows = [np.flatnonzero(g == u) for u in np.unique(g)]
    d = []
    for _ in range(n):
        k = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        if 0 < y[k].sum() < len(k):
            d.append(_auc(y[k], b[k]) - _auc(y[k], a[k]))
    return _auc(y, b) - _auc(y, a), *np.percentile(d, [2.5, 97.5])


def _cells(it):
    """The cells `cut` already wrote, or a cut: re-cutting 884 items took 43
    minutes of one core while the card sat idle."""
    got = sorted(str(f) for f in (OUT / "cells" / str(it["id"])).glob("*.png"))
    if got:
        return got
    try:
        return cut(it)
    except Exception:
        return None


def heads(db, items):
    """The deployed heads on the whole montage against three ways of using
    its cells instead:

        mean   - the normalised mean of the cells' vectors, one vector per item
        random - one seeded random cell, which is what storing a single frame
                 in place of the montage would give
        frames - every cell scored as an artwork of its own, carrying its
                 item's label; AUC over cells, the whole arm replicated to
                 match, bootstrapped by item. `pool` is the per-item mean of
                 those cell scores.

    The reject gate's file features (size, colour stats, source) are the
    montage's for every arm - a frame stored alone would have its own - so the
    cell arms are compared on the embedding half only.

    The sample's 300 items carry too few labels to say anything, so this reads
    every labelled sheet/montage instead. Cell vectors are cached in heads.npz.
    """
    from pad import embed, medium, reject, suspects, util

    lab = medium.labels(db)
    rej = dict(db.execute(
        "SELECT image_id, bool_and(ok) FROM verdicts WHERE model LIKE 'reject%'"
        " GROUP BY image_id"))
    ids = set(lab) | set(rej)
    rows = db.execute(
        "SELECT i.id, i.sheet, i.source, i.clean_path, m.meta->'grid' AS grid,"
        " jsonb_exists(m.meta->'grid', 'cells') AS gif"
        " FROM images i JOIN image_side m ON m.image_id = i.id"
        # retired rows too: a reject takes the row out of `live`, so a live-only
        # read keeps the labels' positives and loses most of their negatives.
        # A purged file drops out at cut().
        " WHERE i.sheet > 0 AND i.clean_path IS NOT NULL"
        " AND jsonb_exists(m.meta, 'grid') AND i.id = ANY(?)", (sorted(ids),)).fetchall()
    its = [{"id": r["id"], "kind": "gif" if r["gif"] else "sheet", "source": r["source"],
            "path": r["clean_path"],
            "grid": r["grid"] if isinstance(r["grid"], dict) else json.loads(r["grid"])}
           for r in rows]
    for n, (it, c) in enumerate(zip(its, util.tmap(_cells, its, workers=8))):
        it["cells"] = c
        if n % 200 == 0:
            print(f"cells {n}/{len(its)}", flush=True)
    its = [i for i in its if i["cells"] and len(i["cells"]) >= 2]
    vec = suspects.vectors(db, [i["id"] for i in its])
    its = [i for i in its if i["id"] in vec]
    ids = [i["id"] for i in its]
    print(f"{len(its)} labelled items with >=2 drawn cells "
          f"({sum(i['kind'] == 'gif' for i in its)} montages)", flush=True)
    counts = np.array([len(i["cells"]) for i in its])
    cache = OUT / "heads.npz"
    z = np.load(cache) if cache.exists() else None
    if z is not None and list(z["ids"]) == ids and list(z["counts"]) == list(counts):
        V = z["V"]
    else:
        V = embed.images([c for i in its for c in i["cells"]]).astype(np.float32)
        np.savez(cache, ids=ids, counts=counts, V=V)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    owner = np.repeat(np.arange(len(ids)), counts)
    rng = np.random.default_rng(SEED)
    pick = start + rng.integers(0, counts)
    M = np.stack([V[s:s + c].mean(0) for s, c in zip(start, counts)])
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    W = np.stack([vec[i] for i in ids]).astype(np.float32)

    mm = medium.load(reject.frozen()["medium"])
    fr = {"medium": medium.predict(mm, V)[0],
          "reject": reject.predict(db, [ids[o] for o in owner], V)}
    arms = {"medium": {"whole": medium.predict(mm, W)[0], "mean": medium.predict(mm, M)[0]},
            "reject": {"whole": reject.predict(db, ids, W), "mean": reject.predict(db, ids, M)}}
    for h in arms:
        arms[h]["random"] = fr[h][pick]
        arms[h]["pool"] = np.bincount(owner, fr[h]) / counts
    kind = np.array([i["kind"] for i in its])
    lbls = {"medium": {i: v[0] for i, v in lab.items()},
            "reject": {i: int(not v) for i, v in rej.items()}}
    res = {}
    for k in ("sheet", "gif", "all"):
        sel = np.ones(len(ids), bool) if k == "all" else kind == k
        for head, lbl in lbls.items():
            j = [n for n, i in enumerate(ids) if sel[n] and i in lbl]
            y = np.array([lbl[ids[n]] for n in j])
            if len(set(y)) < 2:
                print(f"{head} {k}: n={len(y)}, one class")
                continue
            a = arms[head]["whole"][j]
            r = res[f"{head}/{k}"] = dict(n=len(y), pos=int(y.sum()), whole=_auc(y, a))
            for arm in ("mean", "random", "pool"):
                d, lo, hi = _boot(y, a, arms[head][arm][j])
                r[arm] = dict(auc=_auc(y, arms[head][arm][j]), d=d, lo=lo, hi=hi)
            f = np.flatnonzero(np.isin(owner, j))
            yf = np.array([lbl[ids[o]] for o in owner[f]])
            d, lo, hi = _boot(yf, arms[head]["whole"][owner[f]], fr[head][f], g=owner[f])
            r["frames"] = dict(n=len(f), auc=_auc(yf, fr[head][f]), d=d, lo=lo, hi=hi)
            print(f"{head:6} {k:5} n={len(y):4} pos={int(y.sum()):4}  whole {r['whole']:.4f}"
                  + "".join(f"  {arm} {r[arm]['auc']:.4f} {r[arm]['d']:+.4f}"
                            f" [{r[arm]['lo']:+.4f}, {r[arm]['hi']:+.4f}]"
                            for arm in ("mean", "random", "pool", "frames")), flush=True)
    _save("heads.json", res)


def deck(items):
    """deck.json for /ab: the side each arm lands on is dealt here, per row."""
    rng = random.Random(SEED + 1)
    tx = texts(items)
    cards = [{"id": i["id"], "kind": i["kind"], "stratum": i["stratum"],
              "cells": len(i["cells"]),
              "rows": [dict(zip(("model", "a", "b", "a_is"),
                                (m, w, c, "whole") if rng.random() < 0.5 else
                                (m, c, w, "cells")))
                       for m, (w, c) in tx[i["id"]].items()]} for i in items]
    rng.shuffle(cards)       # strata and kinds interleaved: half a deck is a sample
    (OUT / "deck.json").write_text(json.dumps(cards))
    print(f"{len(cards)} cards -> {OUT / 'deck.json'}")


def score(db, items):
    """Per model and kind: P(cells better) - P(whole better), ties in the
    denominator, with a bootstrap 95% interval; made-up subjects per arm; and
    what the cells arm costs against the whole one."""
    kind = {i["id"]: i["kind"] for i in items}
    got = [(r[0], json.loads(r[1])) for r in db.execute(
        "SELECT image_id, value FROM image_facts WHERE attr='sheet_ab' AND source='human'")]
    rng = np.random.default_rng(0)
    for m in ("wd", "florence", "qwen"):
        for k in ("sheet", "gif", "all"):
            v = [a[m] for i, a in got if k == "all" or kind.get(i) == k]
            if not v:
                continue
            x = np.array([{"cells": 1, "whole": -1}.get(a["pick"], 0) for a in v])
            boot = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            bw = np.mean([a["bad_whole"] for a in v])
            bc = np.mean([a["bad_cells"] for a in v])
            print(f"{m:8} {k:5} n={len(x):3}  cells {(x == 1).sum():3} whole {(x == -1).sum():3}"
                  f" tie {(x == 0).sum():3}  net {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                  f"  made-up/card whole {bw:.2f} cells {bc:.2f}")
    for m, w, c in (("wd", "wd-whole", "wd-cells"), ("florence", "florence-whole", "florence-cells"),
                    ("qwen", "qwen-whole", "qwen-cells")):
        tw, tc = _load(f"{w}.json")["sec"], _load(f"{c}.json")["sec"]
        extra = (_load(f"{m}-merged.json") or {}).get("sec", 0)
        print(f"cost {m:8} whole {tw:6.0f}s  cells {tc:6.0f}s + merge {extra:4.0f}s"
              f"  = {(tc + extra) / tw:.1f}x")
    z = np.load(_p("siglip.npz"))
    print(f"cost siglip   whole {float(z['tw']):6.0f}s  cells {float(z['tc']):6.0f}s"
          f"  = {float(z['tc']) / float(z['tw']):.1f}x")


if __name__ == "__main__":
    db = dbmod.connect()
    for step in sys.argv[1:]:
        if step == "sample":
            sample(db)
            continue
        items = _load("sample.json")
        {"torch": lambda: torch_arms(items), "llm": lambda: llm_arms(items),
         "heads": lambda: heads(db, items), "deck": lambda: deck(items),
         "score": lambda: score(db, items)}[step]()

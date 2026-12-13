"""Other judges on the content chip deck: who answers a noun chip like the owner?

`content_chips.judged` is the truth - one yes/no per (image, noun) from a
person. Every judge here is asked the same thing about the same image,
`Q`, one noun at a time, and reduced to yes/no so a model with no token
probabilities (Claude) sits on the same scale as one that has them.

* **local MODEL** - a llama.cpp endpoint. `content_vlm.ask("yesno-img")` with
  `Q` swapped in: the image comes first in the message, so every noun of an
  image shares it as a prefix and the slot's KV skips re-encoding it; the
  printed prefill tok/req says whether it did. Stores P(yes) of yes+no.
* **export** - the same PNG the endpoint is sent, on disk, in batches of
  `BATCH` images, for judges that are handed a file instead of a request
  (Claude subagents). They write `{id: {noun: 0|1}}` to `noun_judges-NAME.json`
  in pieces, `DIR/NAME/*.json`, which `tally` merges.
* **tally** - accuracy, precision, recall and Cohen's kappa against the
  owner, 95% bootstrap over images (chips of one image are not independent),
  then kappa between every pair of judges on the chips both answered, and
  same-noun pair AUC for the judges that gave a probability.
* **ens A B** - the equal-weight mean of two judges' logits as one more judge,
  tallied, then paired against each member.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/noun_judges.py export
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/noun_judges.py local qwen3-vl
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/noun_judges.py tally
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pad import attrs, caption, util
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
import content_vlm as cv  # noqa: E402
from content_chips import judged, pairs  # noqa: E402

Q = "Does it contain {}? Answer yes or no."
DIR = cv.SCRATCH / "noun_judges"
BATCH = 10


def out(name):
    return cv.SCRATCH / f"noun_judges-{name}.json"


def chips(db):
    c = {}
    for i, n, _, _ in judged(db):
        c.setdefault(i, []).append(n)
    paths = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images WHERE id = ANY(?)",
                            (list(c),)).fetchall())
    return c, paths


def local(db, model, workers):
    c, paths = chips(db)
    attrs.MODEL, cv.YESNO = model, Q
    res, t0, n = {}, time.time(), 0
    for i, r in util.tmap(lambda i: (i, cv.ask("yesno-img", paths[i], c[i])), list(c), workers=workers):
        if r:
            res[str(i)] = r["yes"]
        n += 1
        if n % 50 == 0:
            print(f"  {n}/{len(c)} images, {len(cv.PREFILL) / (time.time() - t0):.1f} req/s", flush=True)
    out(model).write_text(json.dumps(res))
    dt = time.time() - t0
    print(f"{model}: {len(res)} images, {len(cv.PREFILL)} requests, {len(cv.PREFILL) / dt:.1f} req/s,"
          f" prefill {sum(cv.PREFILL) / max(len(cv.PREFILL), 1):.0f} tok/req -> {out(model)}")


def export(db):
    from PIL import Image
    c, paths = chips(db)
    (DIR / "img").mkdir(parents=True, exist_ok=True)
    cards = []
    for i in sorted(c):
        im = caption.prepare(paths[i])
        if im is None:
            continue
        im.thumbnail((caption.LLM_MAX_PX, caption.LLM_MAX_PX), Image.NEAREST)
        p = (DIR / "img" / f"{i}.png").resolve()
        im.save(p)
        cards.append({"id": i, "image": str(p), "nouns": c[i]})
    for k in range(0, len(cards), BATCH):
        (DIR / f"batch-{k // BATCH:03d}.json").write_text(json.dumps(cards[k:k + BATCH], indent=1))
    print(f"{len(cards)} images, {sum(len(x['nouns']) for x in cards)} chips,"
          f" {-(-len(cards) // BATCH)} batches -> {DIR}")


def merge():
    """A file-fed judge's pieces into its one answers file."""
    for d in DIR.iterdir() if DIR.exists() else ():
        if d.is_dir() and d.name != "img":
            res = {}
            for f in sorted(d.glob("*.json")):
                for i, a in json.loads(f.read_text()).items():
                    res[i] = {n: float(v in (1, True, "yes")) for n, v in a.items()}
            out(d.name).write_text(json.dumps(res))


def ens(names):
    """Equal-weight mean of the judges' logits, written as one more judge."""
    J = [json.loads(out(n).read_text()) for n in names]
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    res = {i: {n: float(1 / (1 + np.exp(-np.mean([lg(j[i][n]) for j in J]))))
               for n in a if all(n in j.get(i, {}) for j in J)} for i, a in J[0].items()}
    out("+".join(names)).write_text(json.dumps(res))


def paired(db, names, boots=1000):
    """The ensemble minus each member, on the same resampled images: the two
    intervals in `tally` overlap whether or not the difference is real."""
    rows = judged(db)
    G = {n: {(int(i), k): p for i, a in json.loads(out(n).read_text()).items() for k, p in a.items()}
         for n in ["+".join(names), *names]}
    rows = [r for r in rows if all((r[0], r[1]) in g for g in G.values())]
    of = {id(c): i for i, _, _, c in rows}
    auc = {n: pairs(rows, lambda k, c, g=g: g[of[id(c)], k], boots=boots) for n, g in G.items()}
    img, y = np.array([r[0] for r in rows]), np.array([r[2] for r in rows])
    ids = np.unique(img)
    col = np.searchsorted(ids, img)
    rng = np.random.default_rng(0)
    W = [np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[col] for _ in range(boots)]
    ok = {n: (np.array([g[r[0], r[1]] >= 0.5 for r in rows]) == y).astype(float) for n, g in G.items()}
    e = "+".join(names)
    for b in names:
        d = auc[e][4] - auc[b][4]
        a = [np.average(ok[e] - ok[b], weights=w) for w in W]
        print(f"  {e} - {b}: same-noun pairs {auc[e][0] - auc[b][0]:+.4f}"
              f" [{np.nanpercentile(d, 2.5):+.4f}, {np.nanpercentile(d, 97.5):+.4f}]"
              f"  accuracy {ok[e].mean() - ok[b].mean():+.4f}"
              f" [{np.percentile(a, 2.5):+.4f}, {np.percentile(a, 97.5):+.4f}]")


def kappa(a, b, w=None):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(a, b, sample_weight=w) if len(set(a) | set(b)) > 1 else float("nan")


def tally(db, boots=1000):
    merge()
    rows = judged(db)
    truth = {(i, n): ok for i, n, ok, _ in rows}
    print(f"{len(rows)} chips on {len({r[0] for r in rows})} images, {sum(truth.values())} yes by the owner")
    J = {f.stem[len("noun_judges-"):]: {(int(i), n): p for i, a in json.loads(f.read_text()).items()
                                        for n, p in a.items()}
         for f in sorted(cv.SCRATCH.glob("noun_judges-*.json"))}
    rng = np.random.default_rng(0)
    print("  judge          chips  says yes  accuracy [95%]          precision  recall  kappa [95%]"
          "             same-noun pairs [95%]")
    for name, got in J.items():
        ks = [k for k in truth if k in got]
        img = np.array([k[0] for k in ks])
        y = np.array([truth[k] for k in ks])
        h = np.array([got[k] >= 0.5 for k in ks])
        ids = np.unique(img)
        col = np.searchsorted(ids, img)
        bs = []
        for _ in range(boots):
            w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[col]
            bs.append((np.average(y == h, weights=w), kappa(y, h, w)))
        (alo, klo), (ahi, khi) = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        line = (f"  {name:13s}  {len(ks):5d}  {h.mean():8.3f}  {(y == h).mean():.3f} [{alo:.3f}, {ahi:.3f}]"
                f"   {y[h].mean():9.3f}  {h[y].mean():6.3f}  {kappa(y, h):.3f} [{klo:.3f}, {khi:.3f}]")
        if len({got[k] for k in ks}) > 2:  # a probability, not a verdict
            v, n, lo, hi = _pairs(rows, got, boots)
            line += f"   {v:.3f} [{lo:.3f}, {hi:.3f}] of {n}"
        print(line)
        miss = Counter(("said yes, owner no" if a else "said no, owner yes") for a, b in zip(h, y) if a != b)
        print(f"                 {dict(miss)}")
    names = ["owner", *J]
    J["owner"] = {k: float(v) for k, v in truth.items()}
    print("  kappa between judges, on the chips both answered:")
    print("  " + " " * 14 + "".join(f"{n[:12]:>14s}" for n in names))
    for a in names:
        cells = []
        for b in names:
            ks = [k for k in truth if k in J[a] and k in J[b]]
            cells.append(f"{kappa([J[a][k] >= 0.5 for k in ks], [J[b][k] >= 0.5 for k in ks]):14.3f}")
        print(f"  {a[:12]:14s}" + "".join(cells))


def _pairs(rows, got, boots):
    """`content_chips.pairs` wants a scorer over (noun, card); the card is the
    only handle on the image, so the answers are keyed by its identity."""
    rs = [r for r in rows if (r[0], r[1]) in got]
    of = {id(c): i for i, _, _, c in rs}
    v, n, lo, hi, _ = pairs(rs, lambda n, c: got[of[id(c)], n], boots=boots)
    return v, n, lo, hi


def main():
    db = dbmod.connect()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tally"
    if cmd == "local":
        local(db, sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else attrs.PARALLEL)
    elif cmd == "export":
        export(db)
    elif cmd == "ens":
        ens(sys.argv[2:])
        tally(db)
        paired(db, sys.argv[2:])
    else:
        tally(db)


if __name__ == "__main__":
    main()

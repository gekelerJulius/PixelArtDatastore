"""Entry 109: a linear author head on the stored SigLIP2 vectors.

Fits within-class whitening (Sw^-1/2, shrunk) and then the top between-class
directions on authors of one site that are not held out, on `image_author`'s
cleaned labels, one image per group so a copy or recolour is never the
positive. Closed form: two eigendecompositions of a 1152x1152 matrix, no card.
The shrinkage and the rank are picked on a tenth of the *training* authors and
the eval sets are scored once.

Scored as mAP@10 beside plain SigLIP2 on
* frozen  - `visreg_eval.authors`, the pixilart held-out set as it has always
  been drawn, raw uploader labels (0.246 is this number);
* cleaned - the same rows minus those `image_author` no longer credits to
  their uploader (proved reposts), labelled by the resolved key;
* reddit  - held-out reddit authors, same 1-in-10 hash, under the pixilart
  head (transfer) and under a head fit on reddit.
The difference gets a 95% interval from a bootstrap over authors.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python -m probes.author_space
"""
import json
from pathlib import Path

import numpy as np

from pad import bench, db as dbmod, dupes, viscache
from probes import visreg_eval
from probes.visreg_eval import _unit, boot

N_AUTH, PER, MIN = 22_000, 10, 5
LAMS, RANKS = (0.01, 0.1, 1.0), (16, 32, 64, 128, 256)
OUT = Path(__file__).with_suffix(".json")
HEAD = dbmod.STORE / "author_space"

# the hash `viscache.held_out` uses, on the uploader string it uses
HELD = "('x' || substr(md5(s.meta->>'author'), 1, 8))::bit(32)::int % 10 = 0"


def draw(c, site):
    """(ids, author, held) for N_AUTH authors of `site`: <= PER images each,
    one per group."""
    c.execute("DROP TABLE IF EXISTS _a")
    c.execute(
        "CREATE TEMP TABLE _a AS SELECT a.image_id, a.author, " + HELD + " held"
        " FROM image_author a JOIN images i ON i.id = a.image_id"
        " JOIN image_side s ON s.image_id = a.image_id WHERE i.state = 'live'"
        " AND a.kind = 'person' AND a.source = 'scrape' AND a.author LIKE ?", (site + "/%",))
    r = c.execute(
        "SELECT image_id, author, held, coalesce((SELECT min(group_id) FROM membership m"
        " WHERE m.image_id = _a.image_id), -image_id) FROM _a WHERE author IN"
        " (SELECT author FROM _a GROUP BY 1 HAVING count(*) >= ? ORDER BY md5(author) LIMIT ?)"
        " ORDER BY image_id", (MIN, N_AUTH)).fetchall()
    seen, by = set(), {}
    for i, a, h, g in r:
        if g not in seen and len(by.setdefault((a, h), [])) < PER:
            seen.add(g)
            by[a, h].append(i)
    pick = [(i, a, h) for (a, h), v in by.items() if len(v) >= 2 for i in v]
    return (np.array([p[0] for p in pick]), np.array([p[1] for p in pick]),
            np.array([p[2] for p in pick], bool))


def vecs(c, ids):
    """Unit SigLIP2 rows for `ids`, and the mask of ids that have one."""
    c.execute("DROP TABLE IF EXISTS _ids")
    c.execute("CREATE TEMP TABLE _ids (image_id bigint PRIMARY KEY)")
    c.executemany("INSERT INTO _ids VALUES (?)", [(int(i),) for i in set(ids.tolist())])
    sid, sv = dupes.vectors(c, device="cpu", where="image_id IN (SELECT image_id FROM _ids)")
    ok = np.isin(ids, sid)
    return _unit(sv.numpy()[np.searchsorted(sid, ids[ok])]), ok


def whiten(x, lab, lam):
    """(mean, Sw^-1/2 with Sw shrunk towards its own mean eigenvalue, Sb)."""
    _, inv = np.unique(lab, return_inverse=True)
    mu = np.zeros((inv.max() + 1, x.shape[1]), np.float64)
    np.add.at(mu, inv, x)
    mu /= np.bincount(inv)[:, None]
    xc = x - mu[inv]
    sw = xc.T @ xc / len(x)
    sw += lam * np.trace(sw) / len(sw) * np.eye(len(sw))
    w, v = np.linalg.eigh(sw)
    p = (v / np.sqrt(w)) @ v.T
    m = (mu - x.mean(0)) @ p
    return p, m.T @ m / len(m)


def head(x, lab, lam, rank):
    p, sb = whiten(x, lab, lam)
    return (p @ np.linalg.eigh(sb)[1][:, -rank:]).astype(np.float32)


def fit(x, lab, tag):
    """The head for (x, lab), its lam and rank picked on a tenth of the authors."""
    u = np.unique(lab)
    dev = np.isin(lab, u[np.random.default_rng(0).permutation(len(u))[:len(u) // 10]])
    best = (-1, None, None)
    for lam in LAMS:
        p, sb = whiten(x[~dev], lab[~dev], lam)
        vec = np.linalg.eigh(sb)[1]
        for rank in RANKS:
            ap = bench.retrieval_hits(_unit(x[dev] @ (p @ vec[:, -rank:]).astype(np.float32)),
                                      lab[dev])[1].mean()
            print(f"  {tag} dev lam {lam} rank {rank}: mAP@10 {ap:.4f}", flush=True)
            best = max(best, (ap, lam, rank))
    base = bench.retrieval_hits(x[dev], lab[dev])[1].mean()
    print(f"  {tag} dev siglip2 {base:.4f}; picked lam {best[1]} rank {best[2]}", flush=True)
    return head(x, lab, *best[1:]), {"lam": best[1], "rank": best[2], "dev": float(best[0]),
                                     "dev_siglip2": float(base), "n": len(x), "authors": len(u)}


def score(res, name, x, lab, heads):
    base = bench.retrieval_hits(x, lab)[1]
    line = {"n": len(x), "authors": len(set(lab)), "siglip2": float(base.mean())}
    for h, w in heads.items():
        ap = bench.retrieval_hits(_unit(x @ w), lab)[1]
        lo, hi = boot(ap - base, lab)
        line[h] = [float(ap.mean()), float((ap - base).mean()), lo, hi]
        print(f"{name:>8} {h:>8}: {ap.mean():.4f} against siglip2 {base.mean():.4f},"
              f" {(ap - base).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f"  ({len(x):,} images, {line['authors']:,} authors)", flush=True)
    res[name] = line


def main():
    c = dbmod.connect()
    res, heads, held = {}, {}, {}
    for site in ("pixilart", "reddit"):
        ids, lab, h = draw(c, site)
        print(f"{site}: {len(ids):,} images of {len(set(lab)):,} authors drawn", flush=True)
        x, ok = vecs(c, ids)
        lab, h = lab[ok], h[ok]
        heads[site], res["fit " + site] = fit(x[~h], lab[~h], site)
        held[site] = (x[h], lab[h])
    HEAD.mkdir(parents=True, exist_ok=True)
    np.savez(HEAD / "head.npz", **heads)

    cache = viscache.Cache()
    ids, lab = visreg_eval.authors(c, cache, viscache.held_out(c, cache))
    x, ok = vecs(c, ids)
    ids, lab = ids[ok], lab[ok]
    score(res, "frozen", x, lab, {"pixilart": heads["pixilart"]})
    key = dict(c.execute("SELECT image_id, author FROM image_author WHERE kind = 'person'"
                         " AND source = 'scrape' AND image_id = ANY(?)", (ids.tolist(),)).fetchall())
    clean = np.array([key.get(int(i), "") for i in ids])
    n = np.unique(clean, return_counts=True)
    keep = np.isin(clean, n[0][(n[1] >= 2) & (n[0] != "")])
    print(f"cleaned: {(clean == '').sum():,} of {len(ids):,} frozen rows are no longer"
          f" their uploader's, {keep.sum():,} kept", flush=True)
    score(res, "cleaned", x[keep], clean[keep], {"pixilart": heads["pixilart"]})
    score(res, "reddit", *held["reddit"], heads)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""Is a dithered GIF a lossy file? `clean._lossy` calls every GIF lossless, so
it gets the exact grid detector. 6VCR's two Reddit GIFs (534897, 537759) were
drawn on a clean 4x grid and re-encoded with a full 252-255 colour palette
whose off-grid pixels sit within Linf 8 of their block's colour (100% and 72%
of them), so the exact detector read k = 1 and the medium gate retired them
at p 0.44. This asks how many live GIFs the tolerant detector would rescue the
same way, and how often it invents a grid on a control, before any change to
`clean`.

Groups, each a random sample of live animated GIFs at exact pixel_scale 1:
* `suspect`: reddit or itch, >= 200 colours (the encoder's signature);
* `control`: pixeljoint, which is curated pixel art saved by pixel tools, at
  any colour count. A tolerant k > 1 there is a grid invented on a lossless
  file, so its rate is the false-positive rate.

Each reads frame 0 through features.fit, as clean does, and reports the exact
grid (features.grid), the tolerant one (clean._detect plus clean's colour
guard), `clean.dither_grid` at each edge threshold in EDGES, and the k that
`clean.restore` now ships, which reads a montage of keyframes rather than
frame 0. clean's tolerant test was the first candidate and is blind to the
case that raised this: it needs 90% of blocks within tol 8, and 6VCR's GIFs
have 86% / 78%. The near-mode test without an edge threshold was the second,
and a flat canvas carried vector drawings and sprites through it. A contact
sheet of rescues at EDGE goes to OUT for the eye, lowest exact agreement first.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/gif_dither.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pad import clean, db, pg, util

OUT = os.environ.get("GIF_DITHER_OUT", "scratchpad/gif_dither")
N = int(os.environ.get("N", "400"))
GROUPS = {
    "suspect": "(i.source LIKE 'reddit%' OR i.source LIKE 'itch%') AND i.n_colors >= 200",
    "control": "i.source LIKE 'pixeljoint%'",
}


def rows(where):
    conn = db.connect()
    got = conn.execute(f"""SELECT i.id, i.path FROM images i
        WHERE i.state = 'live' AND i.path LIKE '%.gif' AND i.n_frames > 1
          AND i.pixel_scale = 1 AND {where}
        ORDER BY {pg.draw('i.id')} LIMIT {N}""").fetchall()
    conn.close()
    return [tuple(r) for r in got]


EDGES = (0.0, 0.8, 0.9, 0.95)
EDGE = 0.9   # the sheets' edge


def probe(job):
    """(id, path, exact k, clean's tolerant k, colours, {edge: dither_grid at
    that edge}, the k clean.restore now ships)."""
    from PIL import Image

    from pad import clean, features
    id_, path = job
    try:
        with Image.open(path) as im:
            a = np.asarray(features.fit(im).convert("RGBA"))
    except Exception:  # noqa: BLE001  (a file that will not open is counted, not fatal)
        return None
    k, med = clean._detect(a)
    colours = len(np.unique(features._as_uint32(a.reshape(-1, 4))))
    if k > 1 and len(np.unique(features._as_uint32(med.astype(np.uint8).reshape(-1, 4)))) > colours:
        k = 1   # clean's guard: a real upscale only removes colours
    try:
        shipped = clean.restore(path)[1]["scale"]   # a montage of keyframes, not frame 0
    except Exception:  # noqa: BLE001
        shipped = None
    return (id_, path, features.grid(a)[0], k, colours, {str(e): clean.dither_grid(a, e) for e in EDGES},
            shipped)


def sheet(rows, name, edge):
    """The eye's sample: native pixels at 2x around the centre, lowest exact
    agreement first, since that is where a smooth frame would hide."""
    from PIL import Image
    hit = sorted((r for r in rows if r[5][edge][0] > 1), key=lambda r: r[5][edge][3])[:48]
    out = Image.new("RGB", (8 * 260, 6 * 260), "black")
    for i, r in enumerate(hit):
        with Image.open(r[1]) as im:
            t = im.convert("RGB")
        w, h = t.size
        out.paste(t.crop((w // 2 - 64, h // 2 - 64, w // 2 + 64, h // 2 + 64)).resize((256, 256), Image.NEAREST),
                  ((i % 8) * 260, (i // 8) * 260))
    out.save(f"{OUT}/{name}.png")
    with open(f"{OUT}/{name}.txt", "w") as f:
        f.writelines(f"{i} {r[0]} k={r[5][edge][0]} at {r[5][edge][1:3]} agreement={r[5][edge][3]:.2f}"
                     f" colours={r[4]}\n" for i, r in enumerate(hit))


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    with ProcessPoolExecutor(util.cores()) as ex:
        for name, where in GROUPS.items():
            rs = rows(where)
            got = res[name] = [r for r in ex.map(probe, rs, chunksize=4) if r is not None]
            n = len(got)
            hit = sum(r[3] > 1 for r in got)
            lo, hi = util.ci(hit, n)
            print(f"{name}: {n} of {len(rs)} read; clean's tolerant k > 1 on {hit} ({hit / n:.3f} [{lo:.3f}, {hi:.3f}])")
            for e in map(str, EDGES):
                hit = [r for r in got if r[5][e][0] > 1]
                lo, hi = util.ci(len(hit), n)
                q = np.quantile([r[5][e][3] for r in hit], [0.1, 0.5]).round(2).tolist() if hit else []
                print(f"  near-mode, strong edges on the grid >= {e}: k > 1 on {len(hit)} ({len(hit) / n:.3f}"
                      f" [{lo:.3f}, {hi:.3f}]), k 2..16 {np.bincount([r[5][e][0] for r in got], minlength=17)[2:].tolist()}"
                      f", exact agreement p10/p50 {q}", flush=True)
            hit = sum((r[6] or 1) > 1 and r[2] == 1 for r in got)
            lo, hi = util.ci(hit, n)
            print(f"  clean.restore as shipped (montage, >= {clean.DITHER_COLOURS} colours): k > 1 on {hit}"
                  f" ({hit / n:.3f} [{lo:.3f}, {hi:.3f}])", flush=True)
    with open(f"{OUT}/probe.json", "w") as f:
        json.dump(res, f)
    for name, got in res.items():
        sheet(got, name, str(EDGE))
    print(f"wrote {OUT}/suspect.png, control.png", file=sys.stderr)


def yardstick():
    """The rows `clean.restore` now rescues, each cleaned both ways (DITHER_COLOURS
    out of reach is the old k = 1 path), embedded by SigLIP2 and read by the
    newest medium round's P(pixel art) and the pref ridge, as the pipeline
    would after a re-clean. Paired, so the CI is on the per-row difference.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/gif_dither.py --yardstick
    """
    from pad import embed, medium, pref
    with open(f"{OUT}/probe.json") as fh:
        got = [r for r in json.load(fh)["suspect"] if (r[6] or 1) > 1]
    paths = {}
    for keep in (False, True):
        for r in got:
            was, clean.DITHER_COLOURS = clean.DITHER_COLOURS, (200 if keep else 10 ** 9)
            try:
                img, info = clean.restore(r[1])
            finally:
                clean.DITHER_COLOURS = was
            assert (info["scale"] > 1) == keep, r[0]
            paths[r[0], keep] = f"{OUT}/y_{r[0]}_{int(keep)}.png"
            img.save(paths[r[0], keep])
    V = embed.images([paths[r[0], k] for k in (False, True) for r in got])
    old, new = V[:len(got)], V[len(got):]
    m = medium.load(medium.models()[-1])
    conn = db.connect()
    X, y, _, _ = pref.data(conn)
    stored = dict(conn.execute("SELECT id, pix_conf FROM images WHERE id = ANY(?)", ([r[0] for r in got],)).fetchall())
    conn.close()
    mdl = pref.model().fit(X, y, ridgecv__sample_weight=pref.weights(y))
    text = {"text": np.asarray(m["text"], np.float32)}
    res = {"n": len(got), "medium": medium.models()[-1]}
    for name, f in (("P(pixel art)", lambda W: medium.predict(m, W)[0]),
                    ("pref", lambda W: np.clip(mdl.predict(medium._x(text, W)), 1, 5))):
        a, b = f(old), f(new)
        lo, hi = util.boot(np.mean, b - a)
        res[name] = {"old": float(a.mean()), "new": float(b.mean()), "diff": float((b - a).mean()),
                     "ci": [float(lo), float(hi)], "rows": [[r[0], float(x), float(z)] for r, x, z in zip(got, a, b)]}
        print(f"{name}: k = 1 {a.mean():.3f} -> grid {b.mean():.3f}, diff {(b - a).mean():+.3f}"
              f" [{lo:+.3f}, {hi:+.3f}], n {len(got)}")
    a = res["P(pixel art)"]
    for cut in (medium.GATE, medium.RETIRE):   # the captioners' gate, and the retirement cut
        print(f"  P >= {cut}: {sum(x >= cut for _, x, _ in a['rows'])} -> {sum(z >= cut for _, _, z in a['rows'])}")
    print(f"  stored pix_conf mean {np.mean([v for v in stored.values() if v is not None]):.3f}"
          f" against the k = 1 path re-run here {a['old']:.3f}")
    with open(f"{OUT}/yardstick.json", "w") as fh:
        json.dump(res, fh)


RETIRED = {"medium": "i.reason LIKE 'medium:v4:gate%'", "reject_gate": "i.reason LIKE 'reject_gate:%'"}


def _fetch(job):
    """(id, path in OUT/retired or None): the purged original back, by the
    url whose sha1 names it (scrape.harvest's naming), only if its sha256 is
    the row's."""
    import hashlib

    from pad import scrape
    id_, sha, url, page = job
    p = f"{OUT}/retired/{id_}.gif"
    if not os.path.exists(p):
        try:
            blob = scrape.get(url, referer=page, accept=scrape.IMAGE_ACCEPT, timeout=30, retries=2)
        except Exception:  # noqa: BLE001  (a dead url is counted, not fatal)
            return id_, None
        if hashlib.sha256(blob).hexdigest() != sha:
            return id_, None
        with open(p, "wb") as f:
            f.write(blob)
    return id_, p


def _both(job):
    """(id, k shipped, P path for k = 1, P path for the grid) - the cleaned images
    written beside the download for the embedder."""
    id_, path = job
    out = []
    for keep in (False, True):
        was, clean.DITHER_COLOURS = clean.DITHER_COLOURS, (200 if keep else 10 ** 9)
        try:
            img, info = clean.restore(path)
        except Exception:  # noqa: BLE001
            return id_, None, None, None
        finally:
            clean.DITHER_COLOURS = was
        out.append(f"{OUT}/retired/{id_}_{int(keep)}.png")
        img.save(out[-1])
    return id_, info["scale"], *out


def retired():
    """The kill-gate before re-downloading the retired half: for N rows of each
    retiring gate in RETIRED (reddit/itch animated GIFs at exact k = 1 with >=
    200 colours, files purged), how many urls still serve the same bytes, how
    many the new rule rescues, and how many of those the newest medium round
    would now pass. P is re-read on the k = 1 path too, since the stored
    pix_conf is from whatever round retired the row.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/gif_dither.py --retired
    """
    import hashlib

    from pad import embed, medium
    from pad.util import tmap
    os.makedirs(f"{OUT}/retired", exist_ok=True)
    m = medium.load(medium.models()[-1])
    conn = db.connect()
    res = {}
    for name, where in RETIRED.items():
        got = conn.execute(f"""SELECT i.id, i.sha256, i.path, s.meta->>'page' FROM images i
            LEFT JOIN image_side s ON s.image_id = i.id
            WHERE i.state = 'rejected' AND {where} AND i.path LIKE '%.gif' AND i.n_frames > 1
              AND i.pixel_scale = 1 AND i.n_colors >= 200
              AND (i.source LIKE 'reddit%' OR i.source LIKE 'itch%')
            ORDER BY {pg.draw('i.id')} LIMIT {N}""").fetchall()
        stem = {os.path.basename(r[2]).split(".")[0]: r for r in got}
        jobs = []
        for (u,) in conn.execute("SELECT url FROM seen WHERE image_id = ANY(?)", ([r[0] for r in got],)):
            r = stem.get(hashlib.sha1(u.encode()).hexdigest())
            if r is not None:
                jobs.append((r[0], r[1], u, r[3]))
        have = [(i, p) for i, p in tmap(_fetch, jobs, 8) if p]
        print(f"{name}: {len(got)} drawn, {len(jobs)} urls, {len(have)} served the same bytes", flush=True)
        with ProcessPoolExecutor(util.cores()) as ex:
            both = [b for b in ex.map(_both, have) if b[1] is not None]
        hit = [b for b in both if b[1] > 1]
        lo, hi = util.ci(len(hit), len(both))
        print(f"  rescued k > 1 on {len(hit)} of {len(both)} ({len(hit) / max(len(both), 1):.3f} [{lo:.3f}, {hi:.3f}])"
              f", k {np.bincount([b[1] for b in hit], minlength=17)[2:].tolist()}", flush=True)
        r = res[name] = {"drawn": len(got), "urls": len(jobs), "served": len(have), "read": len(both),
                         "rescued": [b[0] for b in hit]}
        if hit:
            V = embed.images([b[2] for b in hit] + [b[3] for b in hit])
            a, z = medium.predict(m, V[:len(hit)])[0], medium.predict(m, V[len(hit):])[0]
            lo, hi = util.boot(np.mean, z - a)
            r["p"] = [[b[0], float(x), float(y)] for b, x, y in zip(hit, a, z)]
            print(f"  P(pixel art) {medium.models()[-1]}: k = 1 {a.mean():.3f} -> grid {z.mean():.3f},"
                  f" diff {(z - a).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]; >= {medium.RETIRE}:"
                  f" {(a >= medium.RETIRE).sum()} -> {(z >= medium.RETIRE).sum()} of {len(hit)}", flush=True)
    conn.close()
    with open(f"{OUT}/retired.json", "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    if "--yardstick" in sys.argv:
        yardstick()
    elif "--retired" in sys.argv:
        retired()
    else:
        main()

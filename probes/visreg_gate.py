"""Entry 98's heads gate, step one: a VISReg vector for every labelled image that
still has pixels, as the (ids, D) npz `probes/multitask.py --extra` reads.

    ./gpu-job.sh visreg-gate env -u PYTHONPATH .venv/bin/python probes/visreg_gate.py CKPT

A cache row is read from the cache. Anything else is encoded from its file, and
a row the pipeline never cleaned goes through `clean.restore` in memory first:
2,252 of the ~2,360 reject positives with a file were rejected before `clean`
reached them, against negatives that are nearly all cached and cleaned, so an
uncleaned original beside a cleaned one would let the vector carry the route
and the gate would score that (2026-09-26). Nothing is written but the npz.
"""
import hashlib
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, ".")

from pad import db, medium, suspects, util, viscache, visreg  # noqa: E402

OUT = "visreg_gate.npz"


def _job(args):
    """(id, route, G1 view or None, error) for one row outside the cache."""
    from pad import clean
    i, path, cp = args
    try:
        if cp and cp != path and os.path.exists(cp):
            route, src = "derived", cp
        elif path and os.path.exists(path):
            route, src = "restored", clean.restore(path)[0]
        else:
            return i, "none", None, "no file"
        frame, h, w, n, _ = viscache.encode(src)
        raw = np.frombuffer(frame, np.uint8)
        idx = raw[n * 4:].view(np.uint8 if n <= 256 else np.uint16).reshape(h, w)
        return i, route, viscache.g1(idx, raw[:n * 4].reshape(n, 4)), None
    except (Exception, MemoryError) as e:
        return i, "error", None, f"{type(e).__name__}: {e}"


def main(ckpt):
    import torch
    c = db.connect()
    _, _, ids, _ = suspects._training(c)
    lab = set(map(int, ids)) | set(medium.labels(c)) | {
        i for i, in c.execute("SELECT image_id FROM image_facts WHERE source = 'human'")}
    cache = viscache.Cache()
    j = np.searchsorted(cache.ids, sorted(lab)).clip(0, len(cache) - 1)
    hit = (cache.ids[j] == sorted(lab)) & (cache.hw[j, 0] > 0)
    rows = j[hit]
    rest = sorted(lab - set(cache.ids[rows].tolist()))
    print(f"  {len(lab):,} labelled: {len(rows):,} in the cache, {len(rest):,} from files", flush=True)

    # files first, on CPU: the card is only wanted for the seconds at the end
    info = {r[0]: (r[1], r[2]) for r in c.execute("SELECT id, path, clean_path FROM images WHERE id = ANY(?)",
                                                  (rest,))}
    jobs = [(i, *info.get(i, (None, None))) for i in rest]
    routes, errs, got = Counter(), [], []
    t = time.time()
    for k, (i, route, x, err) in enumerate(util.imap(_job, jobs, chunksize=8)):
        routes[route] += 1
        if err:
            errs.append((i, err))
        else:
            got.append((i, route, x))
        if (k + 1) % 500 == 0:
            print(f"  files: {k + 1:,}/{len(jobs):,} {(k + 1) / (time.time() - t):.0f} img/s"
                  f" {dict(routes)}", flush=True)
    print(f"  files: {len(jobs):,} in {time.time() - t:.0f}s {dict(routes)}", flush=True)
    for i, e in errs[:10]:
        print(f"    {i}: {e}")

    model, dev = visreg.load(ckpt)
    t = time.time()
    out_ids, out_D = [cache.ids[rows]], [visreg.vectors(model, dev, cache, rows)]
    with torch.no_grad(), torch.autocast(dev.split(":")[0], torch.bfloat16, enabled=dev != "cpu"):
        for k in range(0, len(got), 256):
            b = got[k:k + 256]
            out_D.append(model(torch.from_numpy(np.stack([x for *_, x in b])).to(dev))[0]
                         .float().cpu().numpy().astype(np.float16))
            out_ids.append(np.array([i for i, *_ in b], np.int64))
    print(f"  {len(rows) + len(got):,} forward in {time.time() - t:.0f}s, card {visreg._smi()}", flush=True)
    got = [(i, r) for i, r, _ in got]

    ids, D = np.concatenate(out_ids), np.vstack(out_D)
    assert np.isfinite(D.astype(np.float32)).all(), "non-finite vector"
    o = np.argsort(ids)
    route = dict(got)
    sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    np.savez(db.STORE / OUT, ids=ids[o], D=D[o],
             route=np.array([route.get(int(i), "cache") for i in ids[o]]), ckpt=ckpt, sha256=sha)
    print(f"  {len(ids):,} vectors -> {db.STORE / OUT}; {ckpt} sha256 {sha[:16]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

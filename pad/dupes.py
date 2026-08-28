"""Deterministic duplicate detection: exact bytes, then perceptual-hash distance."""
from itertools import combinations

import numpy as np


def exact(db):
    """Byte-identical files. Yields (keeper_id, dup_id)."""
    rows = db.execute(
        "SELECT sha256, group_concat(id) FROM images GROUP BY sha256 HAVING count(*) > 1"
    ).fetchall()
    for _, ids in rows:
        keep, *rest = [int(i) for i in ids.split(",")]
        for d in rest:
            yield keep, d, 0.0


def near(db, column="phash", threshold=8):
    """Near-identical images by Hamming distance on a 64-bit perceptual hash.

    Banded blocking: with threshold+1 bands, any pair within `threshold` bits
    must match on at least one whole band, so we only score real candidates.
    """
    rows = db.execute(f"SELECT id, {column} FROM images").fetchall()
    if len(rows) < 2:
        return
    ids = np.array([r[0] for r in rows])
    # reinterpret, not convert: XOR-distance and band equality are
    # unaffected by the sign-bit offset used to fit sqlite's INTEGER
    h = np.array([r[1] for r in rows], np.int64).view(np.uint64)

    bands = threshold + 1
    width = 64 // bands
    candidates = set()
    for b in range(bands):
        key = (h >> np.uint64(b * width)) & np.uint64((1 << width) - 1)
        order = np.argsort(key, kind="stable")
        splits = np.flatnonzero(np.diff(key[order])) + 1
        for grp in np.split(order, splits):
            if len(grp) > 1:
                candidates.update(combinations(sorted(grp.tolist()), 2))

    for i, j in candidates:
        d = int(np.bitwise_count(h[i] ^ h[j]))
        if d <= threshold:
            yield int(ids[i]), int(ids[j]), float(d)


def record(db, pairs, method):
    db.executemany(
        "INSERT OR REPLACE INTO dupes (a, b, method, score) VALUES (?,?,?,?)",
        [(min(a, b), max(a, b), method, s) for a, b, s in pairs],
    )
    db.commit()


def vectors(db, table="emb_image"):
    """(ids, L2-normalised vectors on the best device) from a vec0 table.

    One loader: dupes and outliers.isolation both want the whole matrix
    resident, and they had two copies of this that could drift on dtype.
    """
    import torch

    rows = db.execute(f"SELECT image_id, embedding FROM {table} ORDER BY image_id").fetchall()
    if not rows:
        return np.empty(0, np.int64), None
    ids = np.array([r[0] for r in rows])
    v = torch.from_numpy(np.frombuffer(b"".join(r[1] for r in rows), np.float32)
                         .reshape(len(rows), -1).copy())
    return ids, v.to("cuda" if torch.cuda.is_available() else "cpu", torch.float16)


def semantic(db, table="emb_image", threshold=0.95, chunk=2048):
    """Cosine-similarity pairs from stored embeddings.

    An all-pairs matmul on the GPU beats 100k per-row KNN queries by orders of
    magnitude, and the vectors are already L2-normalised, so a dot product is
    the cosine. sqlite-vec stays for interactive single-image lookups.
    """
    import torch

    ids, v = vectors(db, table)
    if len(ids) < 2:
        return
    for i in range(0, len(ids), chunk):
        sim = v[i:i + chunk] @ v.T
        # keep the upper triangle only: each pair reported once, never self-paired
        r, c = torch.nonzero(sim >= threshold, as_tuple=True)
        keep = (r + i) < c
        # .numpy() matters: a 1-element torch tensor used as a numpy index is
        # coerced through __index__ to a scalar, silently un-vectorising this
        for a, b, s in zip(ids[(r[keep] + i).cpu().numpy()], ids[c[keep].cpu().numpy()],
                           sim[r[keep], c[keep]].float().cpu().numpy()):
            yield int(a), int(b), float(s)

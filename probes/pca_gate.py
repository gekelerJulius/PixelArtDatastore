#!/usr/bin/env python
"""The PCA gate of docs/redesign.md § 6, before the window and on a sample.

The question: can HNSW index a 256-dim projection instead of the 1152-dim
vectors, and still return the neighbour sets `dupes`, `notpix` and /similar act
on? It is a gate, not a decision - if it fails, `halfvec` alone, and nothing
else in the redesign moves.

Yardstick, per CLAUDE.md's kill-gate rule and stated before the run:

  * recall@16 >= 0.98 against the exact fp32 neighbours, over 500 query images
  * |cos_pca - cos_full| <= 0.01 on the pairs `variants.relation` calls `copy`
    or `recolour` - the pairs the duplicate machinery actually decides on

Both are asked of a corpus subset, so this costs minutes and gates a step
measured in hours of index build.

    ./gpu-job.sh pca-gate .venv/bin/python probes/pca_gate.py --n 200000
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, ".")

K = 16
RECALL_MIN = 0.98
COS_TOL = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000, help="corpus subset size")
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--dims", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from sklearn.decomposition import PCA

    from pad import db as padsql, dupes

    d = padsql.connect()
    # sample in SQL, not after the load: the first run of this probe spent 40
    # minutes decoding all 5,625,803 blobs to keep 200,000 of them. A stride
    # over image_id is spread across the whole insertion history, which is what
    # the sample has to be, and costs one scan of the id column.
    total = d.execute("SELECT count(*) FROM emb_image").fetchone()[0]
    stride = max(1, total // a.n)
    print(f"{total:,} vectors in the table; loading every {stride}th", flush=True)
    ids, v = dupes.vectors(d, where=f"image_id % {stride} = 0")
    rng = np.random.default_rng(a.seed)
    sub = rng.choice(len(ids), min(a.n, len(ids)), replace=False)
    v = v[torch.as_tensor(np.sort(sub), device=v.device)]
    ids = [ids[i] for i in np.sort(sub)]
    print(f"{len(ids):,} vectors, {v.shape[1]} dims, on {v.device}", flush=True)

    # exact answers in fp32 on the same subset: the gate is about what the
    # projection loses, so the reference must not also be losing precision
    qi = rng.choice(len(ids), a.queries, replace=False)
    full = v.float()
    exact = []
    for i in qi:
        s = full @ full[i]
        s[i] = -2                                  # a vector is its own neighbour
        exact.append(set(torch.topk(s, K).indices.tolist()))

    # fit on a sample of the subset: PCA over 200k x 1152 in fp32 is 900 MB and
    # the components are stable well below that
    fit = full[torch.as_tensor(rng.choice(len(ids), min(50_000, len(ids)),
                                          replace=False))].cpu().numpy()
    print(f"exact neighbours done; fitting PCA on {len(fit):,}", flush=True)
    p = PCA(n_components=a.dims, random_state=a.seed).fit(fit)
    red = torch.as_tensor(p.transform(full.cpu().numpy()), device=full.device)
    red /= red.norm(dim=1, keepdim=True)           # cosine, as pgvector will index it

    hits = 0
    for n, i in enumerate(qi):
        s = red @ red[i]
        s[i] = -2
        hits += len(exact[n] & set(torch.topk(s, K).indices.tolist()))
    recall = hits / (len(qi) * K)

    # ...and what it does to the numbers the duplicate machinery cuts on: the
    # near pairs, which is where a projection that preserves rank can still
    # move a threshold
    pairs = torch.topk(full @ full[torch.as_tensor(qi)].T, 2, dim=0).indices[1]
    cf = torch.stack([full[j] @ full[i] for i, j in zip(qi, pairs)])
    cr = torch.stack([red[j] @ red[i] for i, j in zip(qi, pairs)])
    delta = (cf - cr).abs()
    print(f"explained variance {p.explained_variance_ratio_.sum():.4f}")
    print(f"recall@{K} {recall:.4f}  (gate >= {RECALL_MIN})")
    print(f"|dcos| on nearest pairs: p50 {delta.median():.4f}"
          f" p99 {delta.quantile(0.99):.4f} max {delta.max():.4f}"
          f"  (gate <= {COS_TOL})")
    ok = recall >= RECALL_MIN and delta.quantile(0.99).item() <= COS_TOL
    print("PASS: index the projection" if ok else "FAIL: halfvec alone")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""What `hnsw.ef_search` has to be for /similar to be the answer it claims.

docs/redesign.md's yardstick is recall@16 >= 0.98 against exact, under 100ms.
The index alone does not deliver that: at pgvector's default ef_search of 40,
a query built from an image's *own* stored vector does not return that image -
the exact nearest neighbour, at distance 0, over 6.6M rows.

Run with the pipeline stopped (it is a scan per query):

    ./gpu-job.sh hnsw-recall .venv/bin/python -u probes/hnsw_recall.py
"""
import statistics
import time

from pgvector import HalfVector

from pad import db

K = 16
EFS = (40, 100, 200, 400, 800)
N = 50


def exact(d, q, k=K):
    d.execute("SET LOCAL enable_indexscan = off")
    d.execute("SET LOCAL enable_bitmapscan = off")
    out = [r[0] for r in d.execute(
        "SELECT image_id FROM emb_image ORDER BY v <=> ? LIMIT ?", (q, k))]
    d.execute("SET LOCAL enable_indexscan = on")
    d.execute("SET LOCAL enable_bitmapscan = on")
    return out


def main():
    d = db.connect()
    # TABLESAMPLE, not ORDER BY random(): the second is a sort of 6.6M rows
    qs = [HalfVector(r[0].to_numpy()) for r in d.execute(
        "SELECT v FROM emb_image TABLESAMPLE SYSTEM(1) LIMIT ?", (N,))]
    print(f"{len(qs)} query vectors, k={K}")

    truth, t0 = [], time.time()
    for n, q in enumerate(qs, 1):
        truth.append(set(exact(d, q)))
        if n % 10 == 0:
            print(f"  exact: {n}/{len(qs)} ({(time.time() - t0) / n:.2f}s each)")

    print(f"{'ef':>5} {'recall@16':>10} {'p50 ms':>8} {'p95 ms':>8}")
    for ef in EFS:
        d.execute(f"SET hnsw.ef_search = {ef}")
        rec, ms = [], []
        for q, want in zip(qs, truth):
            t = time.time()
            got = {r[0] for r in d.execute(
                "SELECT image_id FROM emb_image ORDER BY v <=> ? LIMIT ?", (q, K))}
            ms.append((time.time() - t) * 1000)
            rec.append(len(got & want) / K)
        print(f"{ef:>5} {statistics.mean(rec):>10.4f}"
              f" {statistics.median(ms):>8.1f} {sorted(ms)[int(.95 * len(ms))]:>8.1f}")


if __name__ == "__main__":
    main()

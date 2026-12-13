"""Which styles did the gates wipe out? (TODO entry 48)

The owner's neighbourhood idea (2026-09-13): a good image dropped at random is
noise; good images dropped together, with their whole neighbourhood, are a style
lost. So: MiniBatchKMeans over SigLIP2 vectors of live rows *and* the three
gates' retirements (rejected rows keep their vector), and per cluster the share
the gates left live. A cluster that empties out is a candidate lost style.

Whether it is a loss is a person's answer, and the person has already given
~tens of thousands of them: every image `gate_five.scores` scores. Those are
assigned to the clusters, and the keep share (score 4-5, or a plain keep) among
*retired* scored members of emptied clusters is the loss estimate, against the
same share among retired members of the clusters the gates thinned without
emptying. The scored images were dealt from decks that pointed somewhere, not
uniformly, so the comparison is between clusters, not an absolute rate.

The sample is 1 in MOD by id, so a cluster's size is xMOD.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/gate_styles.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, dupes, suspects, util  # noqa: E402
from probes.gate_five import scores  # noqa: E402

MOD = 20
K = 1000
SEED = 0
GATES = ("reject_gate", "medium", "reject_suspect")
EMPTY = 0.10      # live share at or under which a cluster has emptied
MIN_N = 50        # sampled members, i.e. ~1,000 corpus images
OUT = "probes/gate_styles.npz"
# a reason is "<gate>:<version and cut>", so the gate is its first field
GATE_SQL = f"split_part(reason, ':', 1) IN {GATES!r}"


def keep(s):
    return (s == 0) | (s >= 4)


def main():
    import torch
    from sklearn.cluster import MiniBatchKMeans

    t0 = time.time()
    db = dbmod.connect()
    pop = (f"image_id IN (SELECT id FROM images WHERE state = 'live'"
           f" OR (state = 'rejected' AND {GATE_SQL}))")
    ids, V = dupes.vectors(db, device="cpu", live=False,
                           where=f"image_id % {MOD} = 0 AND {pop}")
    V = V.float().numpy()
    meta = {i: (st, r, s) for i, st, r, s in db.execute(
        f"SELECT id, state, reason, source FROM images WHERE id % {MOD} = 0"
        f" AND (state = 'live' OR (state = 'rejected' AND {GATE_SQL}))")}
    st = np.array([meta[i][0] if i in meta else "gone" for i in ids])
    rs = np.array([(meta[i][1] or "").split(":")[0] if i in meta else "" for i in ids])
    src = np.array([(meta[i][2] or "").split(":")[0] if i in meta else "" for i in ids])
    live = st == "live"
    print(f"{len(ids):,} sampled ({live.sum():,} live, "
          + ", ".join(f"{g} {(rs == g).sum():,}" for g in GATES)
          + f")  {time.time() - t0:.0f}s", flush=True)

    km = MiniBatchKMeans(K, random_state=SEED, batch_size=8192, n_init=3, verbose=1).fit(V)
    cl = km.labels_
    print(f"kmeans k={K}  {time.time() - t0:.0f}s", flush=True)

    n = np.bincount(cl, minlength=K)
    ls = np.bincount(cl, weights=live, minlength=K) / np.maximum(n, 1)
    big = n >= MIN_N
    emp = big & (ls <= EMPTY)
    print(f"\npooled live share {live.mean():.3f}; clusters with >= {MIN_N} sampled: {big.sum()}")
    for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, .6), (.6, .9), (.9, 1.01)):
        m = big & (ls >= lo) & (ls < hi)
        print(f"  live share [{lo:.2f}, {hi:.2f}): {m.sum():4d} clusters,"
              f" {n[m].sum() * MOD:>10,} corpus images")

    sc, _ = scores(db)
    sv = suspects.vectors(db, sorted(sc))
    hid = [i for i in sorted(sc) if i in sv]
    hcl = km.predict(np.stack([sv[i] for i in hid]).astype(np.float32))
    del sv
    hst = {i for i, in db.execute(
        f"SELECT id FROM images WHERE id = ANY(?) AND state = 'rejected' AND {GATE_SQL}", (hid,))}
    hs = np.array([sc[i] for i in hid])
    hret = np.array([i in hst for i in hid])
    hk = keep(hs)
    print(f"\n{len(hid):,} scored images, {hret.sum():,} of them retired by a gate  {time.time() - t0:.0f}s")

    def read(mask, name):
        m = mask[hcl] & hret
        k, t = int(hk[m].sum()), int(m.sum())
        lo, hi = util.ci(k, t)
        print(f"  {name:<34} retired scored {t:6,}, kept-by-a-person {k:5,}"
              f" = {k / max(t, 1):.3f} [{lo or 0:.3f}, {hi or 0:.3f}]")
        return k, t

    print("keep share among retired images a person scored:")
    read(emp, f"emptied (live <= {EMPTY:.0%})")
    read(big & (ls > EMPTY) & (ls <= .5), "thinned (10-50% live)")
    read(big & (ls > .5), "mostly kept (> 50% live)")

    # the candidate losses: emptied clusters where a person kept retired members
    hk_c = np.bincount(hcl[hret], weights=hk[hret], minlength=K)
    ht_c = np.bincount(hcl[hret], minlength=K)
    order = sorted(np.flatnonzero(emp), key=lambda c: -hk_c[c])
    print(f"\n{emp.sum()} emptied clusters, {n[emp].sum() * MOD:,} corpus images;"
          f" {(ht_c[emp] > 0).sum()} have a scored retired member,"
          f" {(hk_c[emp] > 0).sum()} one a person kept")
    print("  cl    size  live  gate-mix(rg/med/sus)      top source   kept/scored  example ids")
    for c in order[:25]:
        m = cl == c
        mix = "/".join(f"{(rs[m] == g).mean():.2f}" for g in GATES)
        s, cnt = np.unique(src[m], return_counts=True)
        ex = [int(i) for i in ids[m][:4]]
        print(f"  {c:4d} {n[c] * MOD:7,} {ls[c]:.3f}  {mix:<24} {s[cnt.argmax()]:<12}"
              f" {int(hk_c[c]):4d}/{int(ht_c[c]):<4d}  {ex}")

    np.savez_compressed(OUT, ids=ids.astype(np.int32), cl=cl.astype(np.int16), live=live, n=n, ls=ls, emp=emp, hk=hk_c, ht=ht_c)
    print(f"\nwrote {OUT}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

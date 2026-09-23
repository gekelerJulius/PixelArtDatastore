"""Option C's kill-gate: do the gates read the same verdict off the *original*
file's SigLIP2 vector as off the cleaned one's?

If they do, `embed-image` could run before `clean` and the medium / reject-head
verdict retire an image before it costs the CPU lane anything. 39% of what
`clean` finished in the last week was retired afterwards (1.44M of it by
`medium`), and `clean` is the lane the whole pipeline waits on.

Sample: rows added in the last 7 days whose `clean` changed the pixels
(`clean_path <> path`; a row it left alone embeds the same file either way),
live and retired alike, originals that are still on disk. Vectors are the
stored ones against a fresh embed of `path`. The yardstick is verdict flips
per cut, read against how many rows that cut retires - a flip rate that is a
small fraction of the retire rate is a gate that survives the move.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/raw_embed_gate.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, embed, medium, suspects  # noqa: E402

N = int(os.environ.get("N", 3000))
OUT = "probes/raw_embed_gate.npz"


def main():
    db = dbmod.connect()
    rows = db.execute(
        "SELECT id, path, state, reason, n_frames FROM images"
        " WHERE added_at > now() - interval '7 days' AND clean_path IS NOT NULL"
        "   AND clean_path <> path AND embedded_at IS NOT NULL"
        " ORDER BY md5(id::text) LIMIT ?", (N * 3,)).fetchall()
    rows = [r for r in rows if os.path.exists(r["path"])][:N]
    ids = [r["id"] for r in rows]
    have = suspects.vectors(db, ids)
    rows = [r for r in rows if r["id"] in have]
    print(f"{len(rows):,} rows ({sum(r['state'] == 'live' for r in rows):,} live,"
          f" {sum(r['n_frames'] > 1 for r in rows):,} animated)", flush=True)

    t0, got = time.time(), {}
    paths = [r["path"] for r in rows]
    by_path = {r["path"]: r["id"] for r in rows}
    for ps, V in embed.image_batches(paths, batch=32):
        for p, v in zip(ps, V):
            got[by_path[p]] = v
        print(f"  embedded {len(got):,}/{len(rows):,}"
              f"  {len(got) / (time.time() - t0) * 60:.0f}/min", end="\r", flush=True)
    print()
    keep = [r for r in rows if r["id"] in got]
    Vc = np.stack([have[r["id"]] for r in keep]).astype(np.float32)
    Vr = np.stack([got[r["id"]] for r in keep]).astype(np.float32)
    np.savez(OUT, ids=[r["id"] for r in keep], Vc=Vc, Vr=Vr,
             gif=[r["n_frames"] > 1 for r in keep],
             live=[r["state"] == "live" for r in keep])
    report(OUT)


def report(path=OUT):
    z = np.load(path)
    Vc, Vr, gif = z["Vc"], z["Vr"], z["gif"]
    cos = (Vc * Vr).sum(1)
    print(f"n={len(Vc):,}  cos(raw, clean) p5 {np.quantile(cos, .05):.3f}"
          f"  p50 {np.median(cos):.3f}  (gif p50 {np.median(cos[gif]):.3f})")
    m = medium.load(sorted(medium.models())[-1])
    pc, pr = medium.predict(m, Vc)[0], medium.predict(m, Vr)[0]
    h = np.load(".head77.npz")
    w, b = h["coef"][0].astype(np.float32), float(h["b"][0])
    hc, hr = Vc @ w + b, Vr @ w + b
    rows = [("medium p<0.5 retires", pc < .5, pr < .5)]
    # head77's live cut is a top-20% share of the reject tier, not a logit;
    # replay it as the clean-vector score quantile that retires the same share
    for q in (0.8, 0.9, 0.95):
        t = np.quantile(hc, q)
        rows.append((f"head77 >= clean q{q:.2f}", hc >= t, hr >= t))
    for name, a, c in rows:
        for tag, s in (("all", slice(None)), ("gif", gif), ("still", ~gif)):
            a_, c_ = a[s], c[s]
            flip = (a_ != c_).mean()
            lost = (a_ & ~c_).sum()        # clean retires, raw would not
            extra = (~a_ & c_).sum()       # raw retires, clean would not
            print(f"  {name:24s} {tag:5s} n={len(a_):5d} clean retires {a_.mean():.3f}"
                  f"  raw {c_.mean():.3f}  flips {flip:.3f}  (+{extra} / -{lost})")
    print(f"  medium p |raw-clean| p50 {np.median(abs(pr - pc)):.3f}"
          f"  p95 {np.quantile(abs(pr - pc), .95):.3f}")


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()

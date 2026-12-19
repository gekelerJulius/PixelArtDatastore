# Captions for data v2's scenes (2026-11-14): 94% of l4d2's rows trained as "pixel art" because only v1's parts were
# built, not because they have no text: on a 20k sample of v2-only rows the author title is 99.9%, florence2 42%,
# qwen3-vl 24%, and the noun head's tags come off the stored vector for all of them. pad.gen.captions.parts per chunk
# (one 2.4M-id query would hold every vector at once), written as g10e_flow.parts' cache for the full id list, so
# l4_ar.load reads it as it reads v1's.
#   SAMPLE=20000 l4_parts2.py (rate)    l4_parts2.py (the build)
import hashlib, os, pickle, sys, time
import numpy as np
sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
import g10e_flow as F

D2 = "scratchpad/l4d2"


def main():
    ids = np.load(f"{D2}/ids.npy")
    n1 = int(np.load(f"{D2}/n_v1.npy"))
    rest = ids  # v1 rebuilt too: florence2 is kept on any source's word now (caption_match.agrees_any)
    if os.environ.get("SAMPLE"):
        rest = ids[n1:]
        rest = rest[np.random.default_rng(0).choice(len(rest), int(os.environ["SAMPLE"]), replace=False)]
    from pad import db
    from pad.gen import captions
    out, t0, C = [], time.time(), 100_000
    for k in range(0, len(rest), C):
        ch = [int(i) for i in rest[k:k + C]]
        conn = db.connect()
        q = dict(conn.execute("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl' AND image_id = ANY(?)", (ch,)).fetchall())
        conn.close()
        ps = captions.parts([(i, None, q.get(i) or "") for i in ch])
        for i in ch:
            out.append(F.halves(ps[i]))  # no qwen3-vl text leaves title and style "": compose skips the one, the loader the other
        print(f"{k + len(ch)}/{len(rest)} {time.time() - t0:.0f}s", flush=True)
    has = np.mean([any(p[k] for k in ("title", "desc", "tags", "author")) for p in out])
    print(f"{has:.3f} of rows have a content part", flush=True)
    if os.environ.get("SAMPLE"):
        return
    path = f"{D2}/parts_{hashlib.md5(str(list(ids)).encode()).hexdigest()[:10]}.pkl"
    pickle.dump(out, open(path + ".tmp", "wb"))
    os.replace(path + ".tmp", path)  # the trainers glob parts_*.pkl: never a half-written one
    print(f"parts2 done: {path}", flush=True)


if __name__ == "__main__":
    main()

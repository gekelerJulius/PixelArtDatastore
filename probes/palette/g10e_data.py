# G10e's scene set (2026-11-12, owner: more data): Iris's 128-512 px scenes at taste >= 3.0, not 4.0 - 146k with a
# qwen3-vl caption against 51k - each with its taste score, which G10e takes as a condition and is drawn at the bench
# row's own. Larger scenes are not the lever: sides to 1024 add 9.6k. Token maps and palettes straight from the file,
# no RGB kept (data_128_512_4.pkl is 9.9 GB of RGB for 51k). Same rows, crop and tokens as g2_index.prep.
#   MIN_SIDE=128 MAX_SIDE=512 PREF=3.0 g10e_data.py   (CPU)
import json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
import probes.iris_caption as I
import g2_index as G
import tok as T
from pad import db, pg

OUT = "scratchpad/g10e"


def one(job):
    r = I.prepare(job)
    if r is None or min(r[1].shape[:2]) < 128:
        return None
    t, mean, _ = T.tokens(np.ascontiguousarray(r[1][..., :3]))
    return r[0], t, G.pal_vec(mean).astype(np.float16), r[2].split("\n\n")[0]


def main():
    skip = set(json.load(open(G.BENCH_IDS)))
    rs = [r for r in I.rows() if r[0] not in skip]
    conn = db.connect()
    pref = dict(conn.execute("SELECT image_id, conf FROM image_facts WHERE attr = 'pref_pred' AND image_id = ANY(?)",
                             ([r[0] for r in rs],)).fetchall())
    conn.close()
    print(f"{len(rs)} rows", flush=True)
    out, t0 = [], time.time()
    with ProcessPoolExecutor(12) as ex:
        for j, r in enumerate(ex.map(one, rs, chunksize=32)):
            if r is not None:
                out.append(r)
            if j % 10000 == 0:
                print(f"{j}/{len(rs)} {time.time() - t0:.0f}s", flush=True)
    ids, maps, pals, caps = zip(*out)
    pickle.dump({"ids": list(ids), "maps": list(maps), "caps": list(caps),
                 "pref": np.array([pref[i] for i in ids], np.float32)}, open(f"{OUT}/data.pkl", "wb"))
    np.save(f"{OUT}/pals.npy", np.stack(pals))
    print(f"data done: {len(ids)} of {len(rs)}", flush=True)


if __name__ == "__main__":
    main()

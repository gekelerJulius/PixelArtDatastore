"""Precision / recall / density / coverage (Naeem et al. 2020, arXiv 2002.09797) of a sample
set in SigLIP space, beside the same numbers for the bench's own reals. A C2ST near 0.5
says each fake looks like one of ours; it does not say the fakes spread over what ours
cover, and a DDO round that sharpens towards the modes (the paper's own caveat, and
GARDO's for reward fine-tunes) would pass it while recall and coverage fall.

Every row is scored against one reference: REF_N training images from data.pkl that the
bench does not hold, so the reals' rows are the floor at the same n and k (the bench's
own, and a 5-95% band over DRAWS other draws of the same size). Only a fake's gap to that
band means anything; absolute PRDC moves with n and k. The fakes are siglip2 embedded
here and the reals are the stored fp16 `emb_image`, the same split c2st.py --siglip reads.

  taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu .venv/bin/python \
      probes/prdc_check.py scratchpad/iris_palsample/ddo1_chroma/vecs.npz pal_d80

BENCH (probes/bench256.py's dir) swaps the 64 bench for its 256.
"""
import json
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/matched")
REF_N, K, DRAWS = 2048, 5, 20


def main():
    from prdc import compute_prdc

    from pad import db, dupes
    from probes import iris_caption as ic
    vecs, arms = sys.argv[1], sys.argv[2:]
    want = json.load(open(f"{BENCH}/real_ids.json"))
    with open(ic.DATA, "rb") as fh:
        pool = sorted({i for i, _, _ in pickle.load(fh)} - set(want))
    rng = np.random.default_rng(0)
    pick = [int(i) for i in rng.choice(pool, REF_N + DRAWS * len(want), replace=False)]
    ref, other = pick[:REF_N], pick[REF_N:]
    ids, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, want + pick))})",
                           live=False)
    at = {int(i): k for k, i in enumerate(ids)}
    V = V.float().numpy()
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    R, B = V[[at[i] for i in ref if i in at]], V[[at[i] for i in want]]
    z = np.load(vecs)
    # the bench's reals are one draw; DRAWS more of the same n give the floor a spread to read a gap against
    fl = [compute_prdc(R, V[[at[i] for i in other[d * len(want):(d + 1) * len(want)] if i in at]], nearest_k=K)
          for d in range(DRAWS)]
    print(f"reference {len(R)} training reals, k={K}; floor over {DRAWS} draws of {len(want)} other reals:")
    print("  " + "  ".join(f"{k} {np.mean([f[k] for f in fl]):.3f} [{np.percentile([f[k] for f in fl], 5):.3f}, "
                           f"{np.percentile([f[k] for f in fl], 95):.3f}]" for k in fl[0]))
    rows = [("reals", B)] + [(a, z[a].astype(np.float32) / np.linalg.norm(z[a].astype(np.float32), axis=1, keepdims=True))
                             for a in arms]
    for name, X in rows:
        m = compute_prdc(R, X, nearest_k=K)
        print(f"{name:10s} n={len(X):3d}  " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()), flush=True)


if __name__ == "__main__":
    main()

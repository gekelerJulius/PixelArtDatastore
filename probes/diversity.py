"""How varied is a draw set? Mean pairwise SigLIP cosine distance among the 128 draws against the same among the 128
reals of their prompts (dino_c2st.py's vectors), and the share of draws whose nearest other draw is nearer than the
real set's median nearest-neighbour (a mode-collapse count). Draws and reals pair one prompt each, so prompt variety
is in both sides; a draw set below the reals' number has lost variety the prompts did not ask it to lose.

    env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu .venv/bin/python probes/diversity.py DRAW_DIR [ARM]"""
import json
import os
import pickle
import sys

import numpy as np

S = sys.argv[1]
ARM = sys.argv[2] if len(sys.argv) > 2 else (open(f"{S}.arm").read().strip() if os.path.exists(f"{S}.arm") else "pal")
BENCH = os.environ.get("BENCH", "scratchpad/scene128")


def spread(V):
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    D = 1 - V @ V.T
    n = len(V)
    np.fill_diagonal(D, np.inf)
    return D[np.isfinite(D)].mean(), D.min(1)


def main():
    from pad import db, dupes
    want = json.load(open(f"{BENCH}/real_ids.json"))
    ids, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, want))})")
    f = np.load(f"{S}/vecs.npz")[ARM].astype(np.float32)
    mf, nf = spread(f)
    mr, nr = spread(V.float().numpy())
    print(f"{os.path.basename(S)}  pairwise cos dist draws {mf:.4f} reals {mr:.4f} ratio {mf / mr:.3f};  "
          f"nearest-neighbour median draws {np.median(nf):.4f} reals {np.median(nr):.4f}; "
          f"draws nearer than reals' median {np.mean(nf < np.median(nr)):.2f}")


if __name__ == "__main__":
    main()

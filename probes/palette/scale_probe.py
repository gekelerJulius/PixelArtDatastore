# Where is the probes' tell: fine detail or coarse layout? Reals and draws NEAREST-subsampled by 2 and 4 (every kth
# pixel), then the suite's linear probes (l4_ar.Clip.probe, CLIP and DINO). If AUC stays ~0.98 at 4x, the tell is layout
# and content (stage A, the plan); if it falls toward 0.5, it is pixel-level detail (stage B's colouring, speckle).
#   CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/scale_probe.py scratchpad/links2c_720/draws_193027_seed100.pkl
import pickle, sys
import numpy as np

sys.path[:0] = [".", "scratchpad"]
from l4_ar import Clip


def main():
    d = pickle.load(open(sys.argv[1], "rb"))
    real, draw = [np.asarray(x)[..., :3] for x in d["real"]], [np.asarray(x)[..., :3] for x in d["draw"]]
    c = None
    for k in (1, 2, 4):
        R, G = [x[::k, ::k] for x in real], [x[::k, ::k] for x in draw]
        if c is None:
            c = Clip("cpu", R)
        else:
            c.R, c.RD = c.feats(R), c.feats(R, dino=True)
        clip, dino = c.probe(G)
        print(f"subsample {k}: {R[0].shape[0]} px  probe clip {clip:.3f}  dino {dino:.3f}", flush=True)


if __name__ == "__main__":
    main()

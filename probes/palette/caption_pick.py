"""Is the subject in A's spread? (todo/218 arm 2, owner 2026-12-10.) critic_pick.py cached K chain draws a bench window
on real inputs (OUT/draws.npz, pick9: hold1, bmshare1 T 0.3, merge, revise 0.1). This keeps each window's draw whose
SigLIP2 image embedding sits nearest its own caption (as the scene prior reads it), and judges the pick against draw 0
(the control) by what it was not picked on: DINO FD and the paired probes (judges.Judges), and identity by retrieval
among the 256 real windows in DINO's space (top5, chance 2%). Each arm's draws.pkl is subject_match.py's RUN_DIR.
A large pick gain: the subject is there to select (a best-of-K deploy option, and a reward to train on). None: A
cannot draw the subject from its inputs.
    .venv/bin/python probes/palette/caption_pick.py OUT [K]"""
import os
import pickle
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]


def main(out, k=None):
    import torch
    from pad.gen import tokens as T
    from pad.gen.edgecol import eval as E
    from pad.gen.judges import Judges
    from pad.gen.siglip import Sig
    from subject_match import captions, embed
    dev = "cuda"
    C = np.load(f"{out}/draws.npz")
    dms = C["bm"][:int(k)] if k else C["bm"]
    K, NB = dms.shape[:2]
    bench = E.load_bench(dev)
    reals = bench["reals"][:NB]
    fill = lambda i, j: np.asarray(T.fill(dms[i, j, :reals[j].shape[0], :reals[j].shape[1]].astype(np.uint8),  # noqa
                                          bench["own"][j]))[..., :3].astype(np.uint8)
    ims = [[fill(i, j) for j in range(NB)] for i in range(K)]
    sig = Sig(dev)
    cap = captions(dev)[:NB]
    sim = torch.stack([(embed(sig, ims[i]) * cap).sum(1) for i in range(K)]).cpu().numpy()  # (K, NB)
    J = Judges(reals, dev, real_f=bench["real_f"][:NB])
    for arm, pick in (("control", np.zeros(NB, int)), ("cap", sim.argmax(0))):
        draw = [ims[pick[j]][j] for j in range(NB)]
        m = J(draw)
        d = J._dino(draw)  # identity in a space the pick never saw: each draw's rank among the 256 reals
        S = -np.linalg.norm(d[:, None] - J.D[None], axis=-1)
        rank = (S > np.diag(S)[:, None]).sum(1)
        print(f"{arm:8s} dino_top5 {np.mean(rank < 5):.3f}  dino_top1 {np.mean(rank == 0):.3f}  cap_sim "
              f"{sim[pick, np.arange(NB)].mean():.4f}  " + "  ".join(f"{x} {float(v):.3f}" for x, v in m.items()
                                                                     if isinstance(v, (int, float))), flush=True)
        os.makedirs(f"{out}/{arm}", exist_ok=True)
        with open(f"{out}/{arm}/draws.pkl", "wb") as f:
            pickle.dump({"draw": draw, "real": reals, "pick": pick}, f)


if __name__ == "__main__":
    main(*sys.argv[1:])

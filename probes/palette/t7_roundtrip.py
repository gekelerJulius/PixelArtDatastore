"""T7 (idea-survey 08): does a smooth-curve representation keep pixel art's tell? The bench reals go to smooth closed
curves and back to pixels with a plain point-sampling rasteriser, and the judges read the round trip against the reals.

libdepixelize (Kopf-Lischinski) is not installed here, so the curves are each colour's blurred indicator at its 0.5
level set: a boundary under curvature smoothing at scale sigma, which is what a spline fit does to a staircase.
Rasterising is the argmax of the blurred indicators at each pixel centre, so sigma 0 is the identity (the control,
DINO FD 0). This is a lower bound on the round trip's cost: a learned rasteriser (M8) could restore what the plain
one loses, but only what the curve still carries.

    taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= PAD_DEVICE=cpu .venv/bin/python -m probes.palette.t7_roundtrip

Kill line (part 7): the round trip costs more than about 1 DINO FD at the sigma that makes the curves smooth."""
import json
import sys

import numpy as np

SIGMAS = (0.0, 0.6, 0.8, 1.2)  # 0.35 and 0.5 never flip an argmax (a lone pixel keeps it below about 0.55)


def roundtrip(tok, ins, sigma):
    """(G, G) tokens, (G, G) inside -> tokens: each colour's indicator blurred at sigma, the argmax at pixel centres"""
    from scipy.ndimage import gaussian_filter
    if sigma == 0:
        return tok.copy()
    cols = np.unique(tok[ins])
    f = np.stack([gaussian_filter(((tok == c) & ins).astype(np.float32), sigma, mode="nearest") for c in cols])
    out = tok.copy()
    out[ins] = cols[f.argmax(0)][ins]
    return out


def main():
    import torch
    from pad.gen import tokens as T
    from pad.gen.edgecol import nets as N
    from pad.gen.edgecol.eval import load_bench
    from pad.gen.judges import Judges
    torch.set_num_threads(12)
    b = load_bench("cpu")
    btk, reals = b["btk"].numpy(), b["reals"]
    J = Judges(reals, "cpu", real_f=b["real_f"])
    res = {}
    ins = btk != N.OUTT
    for s in (0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5):  # the share of pixels a sigma changes, before the judges
        rt = np.stack([roundtrip(btk[j], ins[j], s) for j in range(len(btk))])
        print(f"sigma {s}: pixels changed {(rt != btk)[ins].mean():.4f}", flush=True)
    for s in SIGMAS:
        rt = np.stack([roundtrip(btk[j], btk[j] != N.OUTT, s) for j in range(len(btk))])
        lr, lt = (N.alinks(torch.from_numpy(x).long(), 4) for x in (btk, rt))
        v = N.valid(torch.from_numpy(btk).long(), 4)
        ims = [np.asarray(T.fill(rt[j, :r.shape[0], :r.shape[1]].astype(np.uint8), b["own"][j]))[..., :3].astype(np.uint8)
               for j, r in enumerate(reals)]
        m = {"pixels_kept": float((rt == btk)[ins].mean()), "links_kept": float((lr == lt)[v].float().mean()),
             "lone_real": float(N.stats(lr, v)[1]), "lone_rt": float(N.stats(lt, v)[1]),
             "ncol_real": float(N.ncol(torch.from_numpy(btk).long()).float().mean()),
             "ncol_rt": float(N.ncol(torch.from_numpy(rt).long()).float().mean())}
        if s > 0:  # sigma 0 is the identity: FD 0 and pixel AUC 0.5, read once (2026-11-29) and not re-judged
            m.update({k: v_ for k, v_ in J(ims).items() if isinstance(v_, float)})
        res[s] = m
        print(f"sigma {s}: " + "  ".join(f"{k} {m[k]:.4f}" for k in ("pixels_kept", "links_kept", "lone_real", "lone_rt",
                                                                  "ncol_rt", "dino_fd32", "clip_fd32", "struct_auc",
                                                                  "pixel_auc", "dino_probe", "clip_probe") if k in m), flush=True)
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "scratchpad/t7_roundtrip.json", "w"), indent=1)


if __name__ == "__main__":
    main()

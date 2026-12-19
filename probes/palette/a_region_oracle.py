# How much of the chain's gap is B colouring A's layout, and how much the layout? Takes the links an eval drew (its
# links.npz), colours each drawn region with the real window's most common token inside it (an oracle B that knows the
# image), and reads the bench judges. Near the eval's own DINO: the layout is the gap, and B fine-tuned on A's links
# has little to gain. Far below: B mis-colours A's regions, and a B-on-A fine-tune (memory b-on-a-partial-redraw) pays.
# The same oracle on the real links is the floor of region-majority colouring itself.
#   .venv/bin/python probes/palette/a_region_oracle.py EVAL_DIR [EVAL_DIR ...]
import json
import sys

import numpy as np

sys.path[:0] = ["."]


def main():
    import torch
    from pad.gen import tokens as T
    from pad.gen.edgecol import eval as E, nets as N
    from pad.gen.judges import Judges
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bench = E.load_bench(dev)
    btk, bins, reals = bench["btk"], bench["bins"], bench["reals"]
    J = Judges(reals, dev, real_f=bench["real_f"])

    def colour(lk):  # each region's most common real token (OUTT outside never counts)
        R = N.regions(lk.float(), bins)
        gl, tk = R["gl"].flatten(), btk.flatten().clamp(max=N.OUTT)
        cnt = torch.zeros(len(btk) * N.GG, N.OUTT + 1, device=dev)
        cnt.index_put_((gl, tk), bins.flatten().float(), accumulate=True)
        m = cnt[:, :N.OUTT].argmax(1)[gl].view(btk.shape)
        return torch.where(bins, m, N.OUTT).cpu().numpy()

    def read(lk):
        dm = colour(lk)
        ims = [np.asarray(T.fill(dm[j, :r.shape[0], :r.shape[1]].astype(np.uint8), bench["own"][j]))[..., :3]
               for j, r in enumerate(reals)]
        return J([x.astype(np.uint8) for x in ims])

    keys = ("dino_fd32", "clip_fd32", "struct_auc", "stat_gap", "pixel_auc")
    for d in sys.argv[1:]:
        z = np.load(f"{d}/links.npz")
        own = json.load(open(f"{d}/metrics.json"))
        for name, lk in (("drawn", z["drawn"]), ("real", z["real"])):
            m = read(torch.from_numpy(lk).to(dev))
            print(f"{d} {name} links, oracle colours: " + "  ".join(f"{k} {m[k]:.3f}" for k in keys if k in m), flush=True)
        print(f"{d} the eval's own B: " + "  ".join(f"{k} {own[k]:.3f}" for k in keys if k in own), flush=True)


if __name__ == "__main__":
    main()

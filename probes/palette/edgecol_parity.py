# Card parity of pad/gen/edgecol/eval against the old links_mdm6 chain: each new eval dir under ROOT whose spec matches an
# old run's is compared draw for draw (links npz, and the painted draws when the old run used the same region B).
#   .venv/bin/python probes/palette/edgecol_parity.py ROOT
import glob
import json
import pickle
import sys

import numpy as np

OLD = {(("off",), 100): ("scratchpad/mapT1/links_45852_sq_off_T1.0_s100.npz", "scratchpad/mapT1/draws_45852_sq_off_T1.0_s100.pkl"),
       ((), 0): ("scratchpad/calgate1/links_45852_none_s0.npz", None)}  # calgate1 drew with an older region B


def main(root):
    for d in sorted(glob.glob(f"{root}/*/")):
        sp = json.load(open(f"{d}/spec.json"))["spec"]
        k = (tuple(sp["a"]["map"]), sp["seed"])
        if k not in OLD:
            continue
        lo, po = OLD[k]
        a, b = np.load(f"{d}/links.npz"), np.load(lo)
        print(d, "spec", k, "links", {f: bool(np.array_equal(a[f], b[f])) for f in ("drawn", "real", "valid")},
              "drawn differ", int((a["drawn"] != b["drawn"]).sum()))
        if po:
            x, y = pickle.load(open(f"{d}/draws.pkl", "rb")), pickle.load(open(po, "rb"))
            print("  draws equal", all(np.array_equal(p, q) for p, q in zip(x["draw"], y["draw"])),
                  "reals equal", all(np.array_equal(p, q[..., :3]) for p, q in zip(x["real"], y["real"])))
        print("  metrics", json.dumps({m: round(v, 4) for m, v in json.load(open(f"{d}/metrics.json")).items() if isinstance(v, float)}))


if __name__ == "__main__":
    main(sys.argv[1])

# Do the eval's probes under-read because their folds split a draw from its own real? (2026-12-10) B colouring the
# real links read dino_probe 0.23: the draw sits next to its real, and a real in the training fold teaches "this scene
# is real". Here each read's cached draws are probed again with folds that keep a draw and its real together
# (judges.probe_auc paired=True) beside the old split folds.
#   taskset -c 8-19 env -u PYTHONPATH PAD_DEVICE=cpu .venv/bin/python probes/palette/probe_regroup.py DIR/draws.pkl ...
import pickle
import sys

sys.path[:0] = ["."]


def main(paths):
    from pad.gen.judges import _Clip, probe_auc
    clip = _Clip("cpu")
    for p in paths:
        d = pickle.load(open(p, "rb"))
        R, X = d["real"], [a[..., :3] for a in d["draw"]]
        out = []
        for name, kw in (("clip", {}), ("dino", {"dino": True})):
            r, x = clip(R, **kw), clip(X, **kw)
            out.append(f"{name}_probe split {probe_auc(r, x, 0.01, 3000):.3f} paired {probe_auc(r, x, 0.01, 3000, paired=True):.3f}")
        print(f"{p}: " + "  ".join(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

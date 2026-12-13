# Is rev2's held-loss rise a loss or a trade? (2026-11-23, part 23.) The eval's held BCE scores the plain task (clean
# context, hidden links only); rev2 trained a_loss(flip=0.2) (flipped context, known links scored too). This scores
# each checkpoint on both, on the bench's held windows with one fixed generator per cell, so the parent and the fork see
# the same masks and flips.
#   .venv/bin/python probes/palette/flip_held_read.py A.pt [A2.pt ...]
import sys

import numpy as np

sys.path.insert(0, ".")


def main(paths):
    import torch
    from pad.gen.edgecol import eval as E
    from pad.gen.edgecol import nets as N
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bench = E.load_bench(dev)
    print("held BCE at 10 / 50 / 90 % hidden; plain = the eval's task, flip0.2 = rev2's training task")
    for p in paths:
        A, step = E.load_net(p, dev)
        with torch.no_grad():
            for flip in (0.0, 0.2):
                row = []
                for r in (0.1, 0.5, 0.9):
                    g = torch.Generator(dev).manual_seed(1)
                    row.append(np.mean([float(N.a_loss(A, m, pl, g, r, flip=flip)) for m, pl in bench["held"]]))
                print(f"{p} (step {step})  {'plain' if not flip else 'flip0.2':8s} " + " / ".join(f"{v:.4f}" for v in row),
                      flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

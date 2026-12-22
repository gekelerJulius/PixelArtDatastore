"""Does a draw show its window's subject? (owner, 2026-12-10: "see if the subject is drawn correctly".) The paired
probes ask whether a draw can be told from its real window, and missed what the sheets showed at guidance 3 (Kirby
pink, a blue bluebird). This reads identity: each draw's SigLIP2 image embedding against all 256 bench windows' real
embeddings, and whether its own window ranks first (top1) or in the first five (top5); chance is 1/256 and 5/256.
margin is its own window's similarity less the mean over the others. Arms of the same seed read the same windows, so
a difference is paired per window.

With --text, each draw against the 256 windows' full captions (SigLIP2 text, as the scene prior reads them, e2e_read's
c) instead: a draw from the caption alone may show the right subject in another layout, which the real-window read
counts as a miss. The reals' own row is the text read's ceiling.

    .venv/bin/python probes/palette/subject_match.py [--text] NAME=RUN_DIR[,RUN_DIR2...] [NAME=...]
A RUN_DIR holds e2e_read.py's draws.pkl (draw and real windows, bench order). The first NAME is the reference."""
import pickle
import sys

import numpy as np

sys.path[:0] = ["."]


def embed(sig, ims):
    import torch
    with torch.no_grad():
        return torch.stack([sig.vec(torch.from_numpy(x).cuda().permute(2, 0, 1).float() / 127.5 - 1, False)
                            for x in ims])


def captions(dev):
    """the bench windows' caption vectors in bench order, as e2e_read.py builds c"""
    import os
    import torch
    sys.path[:0] = ["scratchpad", "probes/palette"]
    from pad.gen.edgecol import eval as E
    bench = E.load_bench(dev)
    os.environ.update({k: v for k, v in bench["env"].items() if v is not None})
    import g10e_flow as F
    from probes.gen_metrics import bench_reals
    ids = bench["ids"]
    p = F.parts(ids, bench_reals()[1])
    del bench
    with torch.no_grad():
        return torch.cat([F.Text(dev).enc([F.full(p[j]) for j in range(i, min(i + 64, len(ids)))])[0].float()
                          for i in range(0, len(ids), 64)])


def read(sig, d, cache, key_of="draw"):
    D = pickle.load(open(f"{d}/draws.pkl", "rb"))
    if "text" in cache:
        R = cache["text"]
    else:
        key = tuple(x.tobytes()[:64] for x in D["real"][:4])  # same seed, same windows: embed the reals once
        if key not in cache:
            cache[key] = embed(sig, D["real"])
        R = cache[key]
    X = embed(sig, D[key_of])
    S = X @ R.T
    own = S.diag()
    rank = (S > own[:, None]).sum(1)
    margin = own - (S.sum(1) - own) / (len(S) - 1)
    return {"top1": (rank == 0).float().cpu().numpy(), "top5": (rank < 5).float().cpu().numpy(),
            "margin": margin.cpu().numpy(), "own": own.cpu().numpy()}


def main():
    from pad.gen.siglip import Sig
    text = "--text" in sys.argv
    sig, cache, runs = Sig("cuda"), {}, {}
    if text:
        cache["text"] = captions("cuda")
    for a in [a for a in sys.argv[1:] if a != "--text"]:
        name, dirs = a.split("=", 1)
        key_of = "draw"
        if name.startswith("reals"):  # the real windows themselves: the text read's ceiling
            key_of = "real"
        reads = [read(sig, d, cache, key_of) for d in dirs.split(",")]
        runs[name] = {k: np.concatenate([r[k] for r in reads]) for k in reads[0]}
    ref = next(iter(runs))
    print(f"{'arm':>10} {'n':>5} {'top1':>6} {'top5':>6} {'margin':>7} {'own':>6}   d_margin (se)  d_top5 (se)")
    for k, r in runs.items():
        line = f"{k:>10} {len(r['top1']):5d} {r['top1'].mean():6.3f} {r['top5'].mean():6.3f}" \
               f" {r['margin'].mean():7.4f} {r['own'].mean():6.3f}"
        if k != ref and len(r["margin"]) == len(runs[ref]["margin"]):
            dm, d5 = r["margin"] - runs[ref]["margin"], r["top5"] - runs[ref]["top5"]
            line += f"   {dm.mean():+.4f} ({dm.std(ddof=1) / len(dm) ** .5:.4f})" \
                    f"  {d5.mean():+.3f} ({d5.std(ddof=1) / len(d5) ** .5:.3f})"
        print(line)


if __name__ == "__main__":
    main()

# The bench windows' scene caption (every part, pooled) and place in the scene, as e2e_read.py computes them for the
# scene prior, saved once so A's trainer can read the AR prior's features on the bench (todo/209 arm 1) without the
# text encoder or the bench scenes' pickle.
#   .venv/bin/python probes/palette/bench_cond.py [DEV]   -> scratchpad/edgecol/bench_cond.pt {c (256, 1152), geo (256, 4)}
import os
import pickle
import sys

sys.path[:0] = [".", "scratchpad", "probes/palette"]


def main():
    import torch
    from pad.gen.edgecol import eval as E
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    bench = E.load_bench(dev)
    os.environ.update({k: v for k, v in bench["env"].items() if v is not None})
    import g10e_flow as F
    from probes.gen_metrics import bench_reals
    ids = bench["ids"]
    data = {r[0]: r[1] for r in pickle.load(open(f"{os.environ['BENCH']}/data.pkl", "rb"))}
    geo = []
    for i in ids:
        h, w = data[i].shape[:2]
        ch, cw = min(h, 64) // 2 * 2, min(w, 64) // 2 * 2
        geo.append(((h - ch) / 2 / h, (w - cw) / 2 / w, h / 512, w / 512))
    del data
    p = F.parts(ids, bench_reals()[1])
    with torch.no_grad():
        c = torch.cat([F.Text(dev).enc([F.full(p[j]) for j in range(i, min(i + 64, len(ids)))])[0].float()
                       for i in range(0, len(ids), 64)])
    torch.save({"c": c.cpu(), "geo": torch.tensor(geo, dtype=torch.float32)}, "scratchpad/edgecol/bench_cond.pt")
    print("bench_cond:", tuple(c.shape), flush=True)


if __name__ == "__main__":
    main()

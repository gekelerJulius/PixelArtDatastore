# The scene prior's plans for the 256 bench windows, drawn as e2e_read.py's plan arm draws them (the deploy cold
# sampler, all of palette and plan hidden, the eval seed), saved as a (256, 16, 16) tensor. An edgecol A run given it
# (train.py --eval-plan) evals on the prior's plans instead of the real ones: its step-0 eval repeats e2e_read's plan arm.
#   SCENE=scratchpad/scene_prior/cap .venv/bin/python probes/palette/prior_bench.py OUT.pt [--seed 0]
import argparse
import os
import sys

sys.path[:0] = [".", "scratchpad", "probes/palette"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import pickle
    import torch
    from pad.gen.edgecol import eval as E
    dev = "cuda"
    bench = E.load_bench(dev)
    os.environ.update({k: v for k, v in bench["env"].items() if v is not None})
    import g10e_flow as F
    os.environ.update(KEEP="0", SCHED="sq", COLD_P="0.8:0.3", COLD_PAL="1:0")
    import scene_read as SR
    import scene_prior as SP
    import cold_start as CS
    from probes.gen_metrics import bench_reals
    ids = bench["ids"]
    data = {r[0]: r[1] for r in pickle.load(open(f"{os.environ['BENCH']}/data.pkl", "rb"))}
    geo = []
    for i in ids:
        h, w = data[i].shape[:2]
        ch, cw = min(h, 64) // 2 * 2, min(w, 64) // 2 * 2
        geo.append(((h - ch) / 2 / h, (w - cw) / 2 / w, h / 512, w / 512))
    del data
    geo = torch.tensor(geo, dtype=torch.float32, device=dev)
    p = F.parts(ids, bench_reals()[1])
    c = torch.cat([F.Text(dev).enc([F.full(p[j]) for j in range(i, min(i + 64, len(ids)))])[0].float()
                   for i in range(0, len(ids), 64)])
    net = SP.SceneNet().to(dev).eval()
    net.load_state_dict({k[7:]: v for k, v in torch.load(f"{SR.SCENE}/best.pt", map_location=dev)["ema"].items()
                         if k.startswith("module.")})
    cells = torch.where(torch.nn.functional.avg_pool2d(bench["bins"][:, None].float(), 4)[:, 0] > 0.5, 0, SP.PK).flatten(1)
    keep = torch.ones(len(c), dtype=torch.bool, device=dev)
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
        pl = torch.cat([CS.draw_p(net, cells[i:i + 128], geo[i:i + 128], c[i:i + 128], keep[i:i + 128], seed=args.seed)[1]
                        for i in range(0, len(c), 128)])
    torch.save(pl.view(-1, 16, 16).cpu(), args.out)
    print(f"{args.out}: {len(pl)} prior plans from {SR.SCENE}, seed {args.seed}")


if __name__ == "__main__":
    main()

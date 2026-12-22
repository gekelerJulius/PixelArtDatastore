# The whole chain drawn end to end on a few bench windows, for the eye (owner, 2026-11-23, part 23): the scene prior
# draws each window's palette, colour count and plan from its caption and geo (cell colours, the deploy default), A
# draws the links, B colours them. Beside it the eval's chain (the real palette, count and plan) and the real window.
#   SCENE=scratchpad/scene_prior/cap .venv/bin/python probes/palette/e2e_sheet.py A.pt B.pt OUT.png [N=8] [A_REVISE=0.3]
import os
import sys

import numpy as np

sys.path[:0] = [".", "scratchpad", "probes/palette"]


def main(a_path, b_path, out, n=8, revise=0.3):
    import dataclasses
    import torch
    from pad.gen import harness, tokens as T
    from pad.gen.edgecol import draw as D, eval as E, nets as N
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bench = E.load_bench(dev)
    os.environ.update({k: v for k, v in bench["env"].items() if v is not None})
    import busy_split
    import g10e_flow as F  # scratchpad's (the bench's setup), before scene_read puts probes/palette first
    import scene_read as SR  # its cell colours; SCENE names the prior
    import scene_prior as SP
    reg = np.array([busy_split.regions(r) for r in bench["reals"]])
    pick = np.argsort(reg)[np.linspace(0, len(reg) - 1, n).round().astype(int)]  # simple to busy
    import pickle
    from probes.gen_metrics import bench_reals
    ids = bench["ids"]
    data = {r[0]: r[1] for r in pickle.load(open(f"{os.environ['BENCH']}/data.pkl", "rb"))}
    geo = []
    for j in pick:  # g10e_flow.setup's geo: the centre window's top and left as shares, the scene's h and w over 512
        h, w = data[ids[j]].shape[:2]
        ch, cw = min(h, 64) // 2 * 2, min(w, 64) // 2 * 2
        geo.append(((h - ch) / 2 / h, (w - cw) / 2 / w, h / 512, w / 512))
    geo = torch.tensor(geo, dtype=torch.float32, device=dev)
    p = F.parts(ids, bench_reals()[1])  # cached per id list, so the bench's own captions
    c = F.Text(dev).enc([F.full(p[j]) for j in pick])[0].float()
    btk, bins, bpv, bpl = (bench[k][pick] for k in ("btk", "bins", "bpv", "bpl"))
    A, B = E.load_net(a_path, dev)[0], E.load_net(b_path, dev)[0]
    ad, bd = dataclasses.replace(D.ADraw(), revise=revise), D.BDraw()
    net = SP.SceneNet().to(dev).eval()
    net.load_state_dict({k[7:]: v for k, v in torch.load(f"{SR.SCENE}/best.pt", map_location=dev)["ema"].items()
                         if k.startswith("module.")})
    KC = torch.from_numpy(np.load(f"{SR.SCENE}/colour_k{SP.NK}.npy")).to(dev)
    cells = torch.where(torch.nn.functional.avg_pool2d(bins[:, None].float(), 4)[:, 0] > 0.5, 0, SP.PK).flatten(1)

    def chain(pv, own, allow, pl, ins_m, seed):
        lk = D.draw_a(A, ins_m, pl, ad, seed=seed)
        dm = D.draw_b(B, pv, bins, allow, pl, lk, bd, seed=seed).cpu().numpy()
        return [np.asarray(T.fill(dm[j, :r.shape[0], :r.shape[1]].astype(np.uint8), own[j]))[..., :3].astype(np.uint8)
                for j, r in enumerate(reals)]

    reals = [bench["reals"][j] for j in pick]
    sheet = {"real": reals}
    with torch.no_grad():
        sheet["real palette + plan"] = chain(bpv, [bench["own"][j] for j in pick], N.used(btk), bpl, btk, 0)
        for seed in (0, 1):
            keep = torch.ones(len(c), dtype=torch.bool, device=dev)
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                pal, pl = SP.draw(net, cells, geo, c, keep, seed=seed)
            u = pal != SP.UNUSED
            u[:, 0] |= ~u.any(1)
            SR.SEED = seed
            lab = SR.cell_colours(pal, KC, u, KC[pal.clamp(max=SP.NK - 1)] * u[..., None])
            own = [{t: lab[j, t].cpu().numpy() for t in u[j].nonzero()[:, 0].tolist()} for j in range(len(u))]
            # A reads the count and the inside off its token map: the drawn count of colours spread over the inside
            ins = btk != N.OUTT
            k = torch.arange(btk[0].numel(), device=dev).view(btk.shape[1:]) % u.sum(1)[:, None, None]
            ins_m = torch.where(ins, k, N.OUTT)
            sheet[f"full chain, seed {seed}"] = chain(lab, own, u, pl.view(-1, 16, 16), ins_m, seed)
    from PIL import Image
    Image.fromarray(harness.tile(sheet, rows=n, block=n)).save(out)
    print(f"{out}: rows simple to busy (real regions {reg[pick].tolist()}), columns {list(sheet)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(v) for v in sys.argv[4:5]), *(float(v) for v in sys.argv[5:6]))

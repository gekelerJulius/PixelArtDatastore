"""Where does the pixel critic fire? Slide its DUO_CROP crop (stride 16) over baseline draws and held reals, average the
crop logits per pixel, and relate each crop's logit to simple crop statistics.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/finish_tell_pixheat.py CRIT.pt DRAWDIR OUT.png [n]"""
import json
import sys

import numpy as np


def stats(q):  # q: (c, c, 3) uint8 native crop
    flat = q.reshape(-1, 3)
    ncol = len(np.unique(flat, axis=0))
    same_r = (q[:, 1:] == q[:, :-1]).all(-1)
    same_d = (q[1:] == q[:-1]).all(-1)
    flatfrac = (same_r.mean() + same_d.mean()) / 2
    # an isolated pixel: differs from all four neighbours (speckle)
    p = q[1:-1, 1:-1]
    iso = np.ones(p.shape[:2], bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        iso &= (p != q[1 + dy:q.shape[0] - 1 + dy, 1 + dx:q.shape[1] - 1 + dx]).any(-1)
    return ncol, flatfrac, iso.mean()


def main(crit, drawdir, out, n=8):
    import torch
    from PIL import Image
    import pad.gen.critics as C
    from pad.gen import config, data
    from pad.gen.reals import snap
    t = config.load("pad/gen/recipes/duo6.toml", config.Train)
    ck = torch.load(crit, weights_only=False)
    cr = C.Critics(t, ck["state"])
    cr.disc.load_state_dict(ck["disc"], strict=False)
    hold = set(json.load(open(t.hold)))
    rows = data.load(t.min_side, t.max_side, t.pref)
    held = [r[1][..., :3] for r in rows if r[0] in hold][:n]
    del rows
    draws = [np.asarray(a)[..., :3] for a in np.load(f"{drawdir}/samples.npz", allow_pickle=True)["pal"]][:n]

    def tens(a):
        x = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 127.5 - 1
        if len(np.unique(a.reshape(-1, 3), axis=0)) > t.ncol_cap:  # as critic_heldout: reals are snapped like the draws
            x = snap(x[None], t.ncol_cap)[0]
        return x

    S, c = 16, C.DUO_CROP
    tiles, recs = [], []
    with torch.no_grad():
        for kind, ims in (("real", held), ("draw", draws)):
            for a in ims:
                x = tens(a).cuda()
                a8 = ((x.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
                H, W = a8.shape[:2]
                cc = min(c, H, W)
                ys = sorted(set(list(range(0, H - cc + 1, S)) + [H - cc]))
                xs = sorted(set(list(range(0, W - cc + 1, S)) + [W - cc]))
                pos = [(y, xx) for y in ys for xx in xs]
                logits = []
                for i in range(0, len(pos), 64):
                    logits.append(cr.pix_logit([x[:, y:y + cc, xx:xx + cc] for y, xx in pos[i:i + 64]]).cpu())
                logits = torch.cat(logits).numpy()
                acc, cnt = np.zeros((H, W)), np.zeros((H, W))
                for (y, xx), l in zip(pos, logits):
                    acc[y:y + cc, xx:xx + cc] += l
                    cnt[y:y + cc, xx:xx + cc] += 1
                    recs.append((kind, l, *stats(a8[y:y + cc, xx:xx + cc])))
                tiles.append((kind, a8, acc / cnt, logits.mean()))
                print(kind, f"{H}x{W}", f"crops {len(pos)} mean {logits.mean():+.2f} min {logits.min():+.2f} max {logits.max():+.2f}", flush=True)

    # sheet: image | heat (red = fake, low logit; green = real), one row per image, fixed scale across all
    lo, hi = -6.0, 6.0
    rowsimg = []
    for kind, a8, h, m in tiles:
        z = ((h - lo) / (hi - lo)).clip(0, 1)
        heat = np.stack([(1 - z) * 255, z * 255, np.zeros_like(z)], -1).astype(np.uint8)
        blend = (0.45 * a8 + 0.55 * heat).astype(np.uint8)
        k = max(1, 256 // max(a8.shape[:2]))
        im = np.concatenate([a8, blend], 1).repeat(k, 0).repeat(k, 1)
        rowsimg.append(Image.fromarray(im))
    Wd = max(r.width for r in rowsimg)
    sheet = Image.new("RGB", (Wd, sum(r.height + 4 for r in rowsimg)), (40, 40, 40))
    y = 0
    for r in rowsimg:
        sheet.paste(r, (0, y))
        y += r.height + 4
    sheet.save(out)

    from scipy.stats import spearmanr
    R = np.array([r[1:] for r in recs], float)
    kinds = np.array([r[0] for r in recs])
    for kind in ("real", "draw"):
        m = kinds == kind
        print(f"{kind}: crops {m.sum()} logit {R[m, 0].mean():+.2f}  ncol {R[m, 1].mean():.1f}  flat {R[m, 2].mean():.3f}"
              f"  iso {R[m, 3].mean():.4f}")
        for j, nm in ((1, "ncol"), (2, "flat"), (3, "iso")):
            print(f"   spearman(logit, {nm}) {spearmanr(R[m, 0], R[m, j]).statistic:+.3f}")
    np.savez(out.replace(".png", ".npz"), R=R, kinds=kinds)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(a) for a in sys.argv[4:5]))

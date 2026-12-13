# Does the drawn scene copy a train window? CLIP B/32 nearest-train cosine of (a) held-out reals, (b) train reals vs the rest of
# train (leave-self-out), (c) A+B draws on held-out plans. If (c) sits above (a) toward 1.0, draws memorise; if below, no copying.
# CPU: DEV=cpu NPOOL=1024 NDRAW=16 CKPT_A=... CKPT_B=... scratchpad/memo.sh   (env as scratchpad/mismatch.sh)
import json, os, sys
import numpy as np
import torch

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm, mdm_diag, links_mdm3 as L3
from mdm import OUTT, used
from links_diag import draw_c
from links_mismatch import load
from pad.gen.colour import from_oklab


def rgb(m, pv):
    lab = pv[torch.arange(len(m))[:, None, None], m.clamp(max=OUTT - 1)]
    im = ((from_oklab(lab) + 1) / 2).clamp(0, 1)
    im = torch.where((m != OUTT)[..., None], im, torch.full_like(im, 0.5))
    return list((im.numpy() * 255).astype(np.uint8))


def main():
    import l4_ar as L4
    n, nd = int(os.environ.get("NPOOL", "1024")), int(os.environ.get("NDRAW", "16"))
    held, train, _ = mdm_diag.data()  # N env = batches' total; the pool comes from `train`, reals from `held`
    A, B = load(L3.LinkNet(), os.environ["CKPT_A"]), load(mdm.Net(), os.environ["CKPT_B"])
    ims = {"train": [], "held": [], "drawn": []}
    for m, pv, pl in train:
        ims["train"] += rgb(m.cpu(), pv.cpu())
    for m, pv, pl in held:
        ims["held"] += rgb(m.cpu(), pv.cpu())
    for m, pv, pl in held[: max(1, nd // len(held[0][0]))]:
        with torch.no_grad():
            lk = L3.draw(A, m, pl, steps=256, seed=3)
            c = draw_c(B, pv, m != OUTT, used(m), pl, seed=3, lk=lk)
        ims["drawn"] += rgb(c.cpu(), pv.cpu())
    clip = L4.Clip(mdm_diag.DEV, ims["train"][:64])
    f = {k: torch.nn.functional.normalize(torch.as_tensor(np.asarray(clip.feats(v))), dim=-1) for k, v in ims.items()}
    out = {}
    for k in ("held", "drawn", "train"):
        s = f[k] @ f["train"].T
        if k == "train":
            s.fill_diagonal_(-1)
        out[k] = dict(n=len(f[k]), nn_cos_mean=float(s.max(1).values.mean()), nn_cos_p95=float(s.max(1).values.quantile(.95)),
                      share_over_0_95=float((s.max(1).values > .95).float().mean()))
        print(k, out[k], flush=True)
    json.dump(out, open(os.path.join(os.environ.get("DIAG_OUT", "scratchpad/cpu_an"), "memorisation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

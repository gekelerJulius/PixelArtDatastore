"""Edge-then-colour's training data: the 64 px windows of the scene maps (scratchpad/s64b, probes/palette/l4_data2.py),
cut and planned as scratchpad/l4_ar.load / canvas and links_mdm6's plan() did, which this replaces bit for bit
(probes/palette/edgecol_train_parity.py)."""
import zlib

import numpy as np

from pad.gen.edgecol import nets as N


class Maps:
    """the token maps, each a zlib blob in one memmap; maps[i] -> (h, w) uint8"""

    def __init__(s, root):
        s.ix, s.blob = np.load(f"{root}/index.npy"), np.memmap(f"{root}/maps.bin", np.uint8, "r")

    def __getitem__(s, i):
        o, n, h, w = s.ix[i]
        return np.frombuffer(zlib.decompress(s.blob[o:o + n]), np.uint8).reshape(h, w)

    def __len__(s):
        return len(s.ix)


def split(root):
    """-> (held ids, train pool): 1 % of v1's rows held out (l4_ar's split), the pool the rest plus v2's readable rows"""
    ix, n1 = np.load(f"{root}/index.npy"), int(np.load(f"{root}/n_v1.npy"))
    perm = np.random.default_rng(0).permutation(n1)
    k = max(n1 // 100, 64)
    return perm[:k], np.concatenate([perm[k:], n1 + np.flatnonzero(ix[n1:, 1] > 0)])  # an unreadable scene has len 0


def canvas(maps, rng, C=N.G):
    """a random even-sided window of each map, flipped half the time, top-left on a C canvas -> (tokens, inside, geo):
    geo the window's top and left as shares of its scene (left mirrored when flipped) and the scene's h, w over 512, as
    l4_ar.canvas gives the scene prior"""
    tk, ins, geo = np.zeros((len(maps), C, C), np.int64), np.zeros((len(maps), C, C), bool), np.zeros((len(maps), 4), np.float32)
    for j, a in enumerate(maps):
        h, w = a.shape
        ch, cw = min(h, C) // 2 * 2, min(w, C) // 2 * 2
        y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        c, fj = a[y:y + ch, x:x + cw], rng.integers(2)
        tk[j, :ch, :cw], ins[j, :ch, :cw] = c[:, ::-1] if fj else c, True
        geo[j] = y / h, (w - cw - x if fj else x) / w, h / 512, w / 512
    return tk, ins, geo


class Planner:
    """the plan: each 4 px cell's nearest of the PK DINOv3 patch centres (PLAN_K), PK where the cell is mostly outside"""

    def __init__(s, plan_k, dev):
        import torch
        from transformers import AutoModel
        s.m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)
        s.skip = 1 + getattr(s.m.config, "num_register_tokens", 0)
        s.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        s.std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
        s.KC = torch.nn.functional.normalize(torch.from_numpy(np.load(plan_k)).float().to(dev), dim=-1)

    def __call__(s, tk, ins, pv):
        """tk (b, G, G) tokens, ins (b, G, G), pv (b, 64, 3) Oklab palettes -> (b, 16, 16)"""
        import torch
        from pad.gen.colour import from_oklab
        F_ = torch.nn.functional
        lab = pv[torch.arange(len(tk), device=tk.device)[:, None, None], tk.clamp(max=N.OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        im = F_.interpolate(im, scale_factor=256 // im.shape[-1], mode="nearest")  # DINO's 16 x 16 patches at 256
        with torch.no_grad():
            hs = s.m(pixel_values=((im - s.mean) / s.std).bfloat16()).last_hidden_state.float()[:, s.skip:]
        c = (F_.normalize(hs, dim=-1) @ s.KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(F_.avg_pool2d(ins[:, None].float(), N.G // 16)[:, 0] > 0.5, c, s.KC.shape[0])


class Data:
    def __init__(s, root, plan_k, dev):
        import torch
        s.maps, s.dev = Maps(root), dev
        s.held, s.pool = split(root)
        s.PV = torch.from_numpy(np.load(f"{root}/pals.npy")).to(dev)  # fp16: 2.55M palettes are 0.65 GB on the card
        s.plan = Planner(plan_k, dev)

    def batch(s, idx, rng, geo=False):
        """-> (m (b, G, G) tokens with OUTT outside, pv (b, 64, 3) the palettes' Oklab, pl (b, 16, 16)[, geo (b, 4)])"""
        import torch
        tk, ins, g = (torch.from_numpy(x).to(s.dev) for x in canvas([s.maps[i] for i in idx], rng))
        pv = s.PV[idx][..., 1:].float()
        out = torch.where(ins, tk, N.OUTT), pv, s.plan(tk, ins, pv)
        return (*out, g) if geo else out

"""Training the palette head (pad.gen.palette.pal_head) beside the LoRA: anchored on each caption's real palette, and
pulled by the critics through the colours the rollout painted in. The anchor is cover only - every real colour
near some candidate - since the drawing picks its n of the 128 (palette.pick), so a candidate no image of this
caption uses is spare, not foreign."""
import numpy as np

from pad.gen.colour import from_oklab, kmeans, oklab
from pad.gen.palette import PAL_SLOTS, pal_head

ROWS = 32  # captions per anchor step


class PalHead:
    def __init__(self, t):
        import torch
        self.t, self.net = t, pal_head().cuda()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-4)

    @staticmethod
    def real_palettes(arrays):
        """-> per image (its colours in Oklab x100, their pixel shares), on the card."""
        import torch
        out = []
        for a in arrays:
            u, cnt = np.unique(a.reshape(-1, 3), axis=0, return_counts=True)
            out.append((oklab(torch.from_numpy(u).float().cuda() / 127.5 - 1) * 100,
                        torch.from_numpy(cnt / cnt.sum()).float().cuda()))
        return out

    def init_from(self, rpal):
        """A fresh head starts on the chunk's own k-means palette in every row, biggest cluster first: the last
        Linear's weight near 0 and its bias the centres, so the anchor starts at a usable palette."""
        import torch
        lab = torch.cat([c[torch.multinomial(w, 512, replacement=True)] for c, w in rpal[:256]]) / 100
        cen = kmeans(lab[None], PAL_SLOTS)[0]
        cen = cen[torch.cdist(lab, cen).argmin(1).bincount(minlength=PAL_SLOTS).argsort(descending=True)]
        with torch.no_grad():
            self.net[-2].weight.mul_(0.01)
            self.net[-2].bias.copy_(torch.atanh(from_oklab(cen).clamp(-0.99, 0.99)).reshape(-1))

    def __call__(self, tv):
        """(b, 2560) caption vectors -> (b, PAL_SLOTS, 3) candidates in [-1, 1]."""
        import torch
        return torch.tanh(self.net(tv))

    def step(self, tpool, rpal, rng, hg, extra):
        """The anchor on ROWS of the chunk's captions, plus HG (pull.weigh's share of the critics' pull) rescaled to
        pal_adv x the anchor's gradient norm."""
        import torch
        self.net.zero_grad(set_to_none=True)
        rows = rng.choice(len(tpool), ROWS)
        P = oklab(self(tpool[rows]), 1e-6) * 100
        aux = 0
        for j, r in enumerate(rows):
            c, w = rpal[r]
            aux = aux + (w * torch.cdist(c, P[j]).min(1).values).sum()
        (self.t.pal_aux * aux / len(rows)).backward()
        an = torch.stack([q.grad.norm() for q in self.net.parameters()]).norm()
        if hg is not None:
            hn = torch.stack([h.norm() for h in hg]).norm()
            extra["pal_adv_g"] = float(hn / (an + 1e-12))
            for q, h in zip(self.net.parameters(), hg):
                q.grad.add_(h, alpha=float(self.t.pal_adv * an / (hn + 1e-12)))
        self.opt.step()
        extra["pal_aux"] = float(aux.detach()) / len(rows)

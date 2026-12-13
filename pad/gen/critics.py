"""The live critics the generator is pulled by (DUO, owner 2026-10-30), each a logit with positive = real:

  sig   light heads on frozen SigLIP2 patch tokens at SIG_LAYERS: the semantic reader
  pix   an ImageNet CNN on DUO_CROP native crops at 4x NEAREST: the speckle SigLIP's 384 px resize blurs into
        "detail". A pixel critic alone is orthogonal to SigLIP's ranking (pixel_pick: rho -0.009), so both stay
  full  the same CNN on the whole native at 2x, since a 64 px crop never judges composition (w_full)
  col   an MLP on a soft colour histogram plus Oklab L structure: colour usage was h19's largest tell left and no
        other critic read it (census 0.69 linear / 0.77 MLP, TODO 184) (w_col)
  mat   a projection discriminator (Miyato & Koyama 2018) that sees the prompt: cos(image head, caption head)
        against a random other caption of the chunk, so any part of the score that ignores the text cancels and its
        pull is alignment only (w_mat)

How they learn is critic_step.py; how they pull the generator is pull.py."""
import numpy as np
import torch

from pad.gen.colour import oklab
from pad.gen.siglip import Sig, Text

SIG_LAYERS = (8, 16, 24)
DUO_CROP = 64      # native px a side of a pixel-critic crop
D_LR = 2e-4        # every critic but the CNN backbones (Train.pix_lr)


def pixel_net(name, scale=4):
    """A pretrained timm backbone with one logit, reading [-1, 1] native crops at SCALE x NEAREST in its own
    normalisation, so a stride-4 stem gives one feature per art pixel. pixel_critic_init.py, 300 steps on deploy's
    fakes: scratch CNN held-out AUC 0.552, scratch ResNet-18 at 4x 0.754, ImageNet ResNet-18 at 4x 0.88-0.91.
    BatchNorm stays on its ImageNet statistics: a critic batch is all fake or all real, and the pull is crops of one
    image, so batch statistics would normalise away the whole-batch excess (speckle everywhere) the critic is for.
    No spectral norm: R1 holds it smooth."""
    import timm
    import torch.nn.functional as F

    class PixelNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = timm.create_model(name, pretrained=True, num_classes=1)
            c = self.m.pretrained_cfg
            self.register_buffer("mean", torch.tensor(c["mean"])[:, None, None], persistent=False)
            self.register_buffer("std", torch.tensor(c["std"])[:, None, None], persistent=False)
            # nothing calls .train() on the critics, so without this the override below never ran: h18's crop
            # critic trained on batch statistics (TODO 184)
            self.train()

        def train(self, mode=True):
            super().train(mode)
            for b in self.modules():
                if isinstance(b, torch.nn.modules.batchnorm._BatchNorm):
                    b.eval()
            return self

        def forward(self, x):
            return self.m(((F.interpolate(x, scale_factor=scale, mode="nearest") + 1) / 2 - self.mean) / self.std)
    return PixelNet()


def col_hist(nat, bins=8):
    """(3, h, w) in [-1, 1] -> sqrt of its soft bins^3 RGB histogram: triangular weights to the two nearest centres per
    channel, so it is differentiable and reads only colours the image has (no resize before it)."""
    c = torch.linspace(-1, 1, bins, device=nat.device)
    w = (1 - (nat.reshape(3, 1, -1) - c[:, None]).abs() * (bins - 1) / 2).clamp(min=0)  # (3, bins, n)
    h = torch.einsum("an,bn,cn->abc", w[0], w[1], w[2]).flatten() / w.shape[-1]
    return (h + 1e-8).sqrt()


def lum_hist(nat):
    """(3, h, w) in [-1, 1] -> sqrt of soft histograms of Oklab L (32 bins) and of |L step| between neighbours (16):
    value structure with the hue gone. On scene128 it adds to the colour histogram, AUC 0.870 -> 0.901 at 4 h (Iris
    h18 0.734 -> 0.778), where reject.STATS add <= 0.007 to both together (probes/tell_census.py, TODO 184)."""
    L = oklab(nat.permute(1, 2, 0), 1e-4)[..., 0]
    d = torch.cat([(L[1:] - L[:-1]).abs().flatten(), (L[:, 1:] - L[:, :-1]).abs().flatten()])

    def soft(v, hi, bins):
        c = torch.linspace(0, hi, bins, device=v.device)
        return (1 - (v[None] - c[:, None]).abs() * (bins - 1) / hi).clamp(min=0).mean(1)
    return (torch.cat([soft(L.flatten(), 1.0, 32), soft(d, 0.5, 16)]) + 1e-8).sqrt()


def flip_to_best(x, g, frac):
    """(3, h, w) image, its critic gradient G, share FRAC: the top FRAC of pixels by first-order gain g . (c - x) take their best
    colour among the image's own palette. The step the generator can take on the grid, where a continuous one dies in the snap."""
    h, w = x.shape[1:]
    flat, gf = x.permute(1, 2, 0).reshape(-1, 3), g.permute(1, 2, 0).reshape(-1, 3)
    pal = torch.unique(flat, dim=0)
    best, j = ((gf @ pal.T) - (gf * flat).sum(1, keepdim=True)).max(1)
    top = best.topk(max(1, int(frac * len(flat)))).indices
    y = flat.clone()
    y[top] = pal[j[top]]
    return y.reshape(h, w, 3).permute(2, 0, 1)


class Critics:
    """Train T's critics, their optimisers and the accuracy each is held at (in STATE, so an hourly restart keeps the
    controller's reading instead of reopening at chance with no pull)."""

    def __init__(self, t, state):
        sn = torch.nn.utils.parametrizations.spectral_norm
        self.t, self.sig = t, Sig("cuda")
        self.disc = torch.nn.ModuleDict({
            "sig": torch.nn.ModuleList(torch.nn.Sequential(
                sn(torch.nn.Conv1d(1152, 128, 1)), torch.nn.LeakyReLU(0.2),
                sn(torch.nn.Conv1d(128, 128, 9, padding=4)), torch.nn.LeakyReLU(0.2),
                sn(torch.nn.Conv1d(128, 1, 1))) for _ in SIG_LAYERS),
            "pix": pixel_net(t.pix_net),
            **({"full": pixel_net(t.pix_net, 2)} if t.w_full else {}),
            **({"col": torch.nn.Sequential(sn(torch.nn.Linear(512 + 48, 256)), torch.nn.LeakyReLU(0.2),
                                           sn(torch.nn.Linear(256, 1)))} if t.w_col else {})}).cuda()
        backbone = ("pix.m.", "full.m.")
        self.d_opt = torch.optim.Adam(
            [{"params": [p for k, p in self.disc.named_parameters() if not k.startswith(backbone)]},
             {"params": [p for k, p in self.disc.named_parameters() if k.startswith(backbone)], "lr": t.pix_lr}],
            lr=D_LR, betas=(0.5, 0.999))
        self.acc = state.setdefault("duo_acc", {"sig": 0.5, "pix": 0.5})
        for k, w in (("col", t.w_col), ("full", t.w_full), ("mat", t.w_mat)):
            if w:
                self.acc.setdefault(k, 0.5)
        self.mat = self.m_opt = None
        if t.w_mat:
            self.mat = torch.nn.ModuleDict({k: torch.nn.Sequential(
                torch.nn.LayerNorm(d), torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, 256))
                for k, d in (("img", 1152), ("txt", 2560))}).cuda()
            self.mat.scale = torch.nn.Parameter(torch.tensor(10.0, device="cuda"))
            self.m_opt = torch.optim.Adam(self.mat.parameters(), lr=D_LR, betas=(0.5, 0.999))
        self.text = Text() if t.w_txt else None
        self.replay, self.replay_t = [], []  # recent fakes (CPU) and their caption vectors, for critic_step

    # the controller (owner, 2026-10-30): each critic's accuracy on fresh fakes is held in Train.duo_acc. Over the top
    # it skips its steps and the generator catches up, under the bottom it takes twice its steps, and its pull fades
    # to 0 as it falls to chance, so a critic that knows nothing steers nothing. StyleGAN2-ADA holds its D the same way.
    def n_steps(self, name):
        a, (lo, hi) = self.acc[name], self.t.duo_acc
        return 0 if a > hi else 2 * self.t.duo_dsteps if a < lo else self.t.duo_dsteps

    def gate(self, name):
        return min(max((self.acc[name] - 0.5) / (self.t.duo_acc[0] - 0.5), 0.0), 1.0)

    def sig_logit(self, nats, grad, pooled=False):
        """[(3, h, w)] -> (b,) logits: the heads' token-mean per tapped layer, summed. grad=False keeps the backbone
        out of the graph (critic steps); the heads always train. pooled=True also returns the same forward's
        (b, 1152) pooled vector, which mat reads."""
        px = torch.cat([self.sig.prep(n.permute(1, 2, 0)) for n in nats])
        with torch.autocast("cuda", torch.bfloat16), torch.set_grad_enabled(grad):
            o = self.sig.m(pixel_values=px, output_hidden_states=True)
        with torch.autocast("cuda", torch.bfloat16):
            ls = sum(h(o.hidden_states[i].transpose(1, 2)).float().mean((1, 2))
                     for h, i in zip(self.disc["sig"], SIG_LAYERS))
        return (ls, o.pooler_output.float()) if pooled else ls

    @staticmethod
    def flip(nats, frac):
        """FRAC of each image's pixels take the colour of a random 4-neighbour: still on the palette and the grid, and the move
        the generator's own snap makes (3-13% of pixels cross a boundary, todo/180)."""
        out = []
        for n in nats:
            dy, dx = [(0, 1), (0, -1), (1, 0), (-1, 0)][int(torch.randint(4, (1,)))]
            move = torch.rand(n.shape[1:], device=n.device) < frac
            out.append(torch.where(move, torch.roll(n, (dy, dx), (1, 2)), n).detach())
        return out

    def aug(self, nats):
        """Every critic input, real or fake, through the same two in-medium moves (Train.aug_flip, aug_shift). In the graph,
        so the generator's pull is the gradient through them; off, it draws nothing and a resume replays exactly."""
        t, out = self.t, []
        for n in nats:
            if t.aug_flip:
                dy, dx = [(0, 1), (0, -1), (1, 0), (-1, 0)][int(torch.randint(4, (1,)))]
                n = torch.where(torch.rand(n.shape[1:], device=n.device) < t.aug_flip, torch.roll(n, (dy, dx), (1, 2)), n)
            if t.aug_shift:
                n = (n + t.aug_shift * torch.randn(3, 1, 1, device=n.device)).clamp(-1, 1)
            out.append(n)
        return out

    def sig_adv(self, nats, rms):
        """Each image moved along the sig critic's own gradient by the L2 length of rms-SD noise: the direction the generator
        will be handed, which random noise (sig_cr) never probes. One backbone backward per image."""
        out = []
        for n in nats:
            n = n.detach().requires_grad_(True)
            g, = torch.autograd.grad(self.sig_logit([n], True)[0], n)
            out.append((n + rms * n.numel() ** 0.5 * g / (g.norm() + 1e-12)).detach())
        return out

    @staticmethod
    def pix_crops(nats, rng, n):
        """N random DUO_CROP native crops per image, each turned and flipped in-medium: [(3, c, c)] * len(nats) * n."""
        out = []
        for nat in nats:
            c = min(DUO_CROP, *nat.shape[1:])
            for _ in range(n):
                y0, x0 = rng.integers(nat.shape[1] - c + 1), rng.integers(nat.shape[2] - c + 1)
                q = torch.rot90(nat[:, y0:y0 + c, x0:x0 + c], int(rng.integers(4)), (1, 2))
                out.append(q.flip(2) if rng.random() < 0.5 else q)
        return out

    def pix_logit(self, crops):
        with torch.autocast("cuda", torch.bfloat16):
            if len({q.shape for q in crops}) > 1:
                return torch.cat([self.disc["pix"](q[None]) for q in crops]).float()[:, 0]
            return self.disc["pix"](torch.stack(crops)).float()[:, 0]

    def full_logit(self, nats, rng):
        """One forward per image (the shapes differ), each flipped at random; no rot90: a scene on its side is not one
        the reals have."""
        with torch.autocast("cuda", torch.bfloat16):
            return torch.cat([self.disc["full"]((n.flip(2) if rng.random() < 0.5 else n)[None]) for n in nats]).float()[:, 0]

    def full_adv(self, n):
        """N moved to the full critic's own best palette flips: a fake for it to train on, so the direction it hands the
        generator is not noise. Its own rng, so the step's draws are the same with the knob on or off."""
        self.adv_n = getattr(self, "adv_n", 0) + 1
        leaf = n.detach().requires_grad_(True)
        g, = torch.autograd.grad(self.full_logit([leaf], np.random.default_rng(self.adv_n))[0], leaf)
        return flip_to_best(n.detach(), g, self.t.full_adv)

    def col_logit(self, nats):
        return self.disc["col"](torch.stack([torch.cat([col_hist(n), lum_hist(n)]) for n in nats]))[:, 0]

    def mat_logit(self, pooled, t, tw):
        """(b, 1152) pooled image, (b, 2560) own and wrong caption vectors -> (b,) logits, positive = real."""
        import torch.nn.functional as F
        i = F.normalize(self.mat["img"](pooled), dim=-1)
        return self.mat.scale * ((i * F.normalize(self.mat["txt"](t), dim=-1)).sum(-1)
                                 - (i * F.normalize(self.mat["txt"](tw), dim=-1)).sum(-1))

    def state_dict(self):
        return {"disc": self.disc.state_dict(), "d_opt": self.d_opt.state_dict(),
                **({"mat": self.mat.state_dict(), "m_opt": self.m_opt.state_dict()} if self.mat is not None else {})}

    def load_state_dict(self, ck):
        have = self.disc.state_dict()  # a head this recipe does not build (w_col = 0) is dropped, not an error: todo/180's one-critic arm
        self.disc.load_state_dict({k: v for k, v in ck["disc"].items() if k in have})
        try:
            self.d_opt.load_state_dict(ck["d_opt"])
        except ValueError:  # the optimiser's param groups were sized for the dropped heads; it restarts (Adam moments only)
            pass
        if self.mat is not None:
            self.mat.load_state_dict(ck["mat"])
            self.m_opt.load_state_dict(ck["m_opt"])

"""The held-out score a checkpoint is kept on: the EMA weights' flow loss over N_EVAL rows at EVAL_T, each row's
noise seeded by its index, so two evals differ only by the weights. edge_gap is logged beside it: the x0 at t 0.3
against its real's edge share, 0 is real density."""
import numpy as np

from pad.gen import iris
from pad.gen.colour import SOFT, oklab

EVAL_T = (0.1, 0.3, 0.5, 0.8)
GAP_T = 0.3


def edge_share(nat, win=8):
    """(1, 3, h, w) -> mean over WIN-px windows of the share of 4-neighbour pairs more than SOFT apart in Oklab."""
    import torch.nn.functional as F
    lab = oklab(nat[0].permute(1, 2, 0), eps=1e-5)
    dy, dx = (lab[1:] - lab[:-1]).norm(dim=-1), (lab[:, 1:] - lab[:, :-1]).norm(dim=-1)
    e = ((dy > SOFT).float()[:, :-1] + (dx > SOFT).float()[:-1]) / 2
    return F.avg_pool2d(e[None, None], win, ceil_mode=True)[0, 0].mean()


def evaluate(model, lora, ema, ev, ev_y, k, target=None):
    """EV [(id, array, caption)] and their tokens EV_Y; EMA the host copy swapped into LORA for the pass; TARGET
    (x_t, t, row) -> velocity in place of the flow target (a distilled run's teacher, whose loss is the score).
    -> (score, metrics), the score the mean loss."""
    import torch
    import torch.nn.functional as F

    def swap():
        for p, e in zip(lora, ema):
            tmp = p.data.clone()
            p.data.copy_(e)
            e.copy_(tmp)
    swap()
    model.eval()
    loss, gap = {t: [] for t in EVAL_T}, []
    with torch.no_grad():
        for j, ((_, a, _), y) in enumerate(zip(ev, ev_y)):
            x = iris.up(a, k)
            eps = torch.randn(x.shape, generator=torch.Generator("cuda").manual_seed(j), device="cuda")
            for t in EVAL_T:
                xt = (1 - t) * x + t * eps
                v = iris.forward(model, xt, torch.full((1,), t, device="cuda"), y)
                tt = torch.full((1,), t, device="cuda")
                loss[t].append(float(F.mse_loss(v.float(), eps - x if target is None else target(xt, tt, j))))
                if t == GAP_T:
                    nat = F.avg_pool2d((xt - t * v.float()).clamp(-1, 1), k)
                    gap.append(float(edge_share(nat) - edge_share(F.avg_pool2d(x, k))))
    model.train()
    swap()
    m = {str(t): float(np.mean(v)) for t, v in loss.items()}
    m["edge_gap"] = float(np.mean(gap))
    return float(np.mean([m[str(t)] for t in EVAL_T])), m

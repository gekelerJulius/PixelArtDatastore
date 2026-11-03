"""The generator's fake for the critics: one deploy draw (pad.gen.solver + finish) from the training row's noise,
with gradient through Train.adt_k of its model calls. A fake drawn any other way is judged for what deploy never
draws (the critics judged something else while the two were separate code)."""
from pad.gen import iris
from pad.gen.finish import finish, hold_dither
from pad.gen.palette import budget
from pad.gen.solver import make


def rollout(model, t, x, y, ny, yn, g, grad, cap, pal=None):
    """X (1, 3, H, W) the real (its shape and K), Y / NY / YN the caption, null and style-less caption tokens, G the
    step's generator, CAP the caption (its colour budget), PAL the head's (1, PAL_SLOTS, 3) [-1, 1] candidates or None
    for a fitted palette. -> (finished native fake, straight-through to the draw; the last call's pre-palette x0),
    each (1, 3, h, w)."""
    import torch
    import torch.nn.functional as F
    s, k = t.sampler, t.k
    keep = set(torch.randperm(s.steps, generator=g, device="cuda")[:t.adt_k].tolist()) if grad else set()
    call = [0]

    def fn(z, tm, _):
        """One row at t = 1 (guidance off there), else the guided mix for both rows. Only the kept calls' caption row
        carries a gradient: with all three on the graph, 12 of ~180 steps in hour 9 ran out of memory."""
        z, tt = z[:1].detach(), tm[:1] / 1000
        with torch.set_grad_enabled(call[0] in keep):
            c = iris.forward(model, z, tt, y).float()
            if len(tm) > 1:
                with torch.no_grad():
                    u, n = iris.forward(model, z, tt, ny).float(), iris.forward(model, z, tt, yn).float()
                c = u + s.cfg * (n - u) + s.style_cfg * (c - n)
        call[0] += 1
        return c if len(tm) == 1 else torch.cat([c, c])

    sol = make(fn, s, k, budget(cap, s), pal)
    dummy = torch.zeros(1, 1, device="cuda")  # fn reads its own rows; the solver only stacks these
    with torch.autocast("cuda", torch.bfloat16):  # deploy samples under autocast, palette fit included
        nat = F.avg_pool2d(sol.rollout(torch.randn(x.shape, generator=g, device="cuda"), dummy, dummy).float(), k)
    with torch.no_grad():
        u8 = ((nat[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        fin = torch.from_numpy(finish(u8, s, hold_dither(cap, s))).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1
    return nat + (fin - nat).detach(), sol.soft.float()

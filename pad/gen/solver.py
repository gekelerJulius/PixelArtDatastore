"""The sampler: Iris's FlowDPM-Solver++ with every step's x0 projected onto the native grid and, from t_fit, onto a
palette. It is a data-prediction solver, so every step is a function of that x0, and the constraint goes there: each
x_t the model sees is heading to a grid image from t = 1, and the drawing adapts to its palette, which a snap
afterwards cannot do. The last update is x <- x0, so the output is the projection itself.

The trainer's rollout and the draw call the same `rollout`, so a training fake is a deploy draw (the critics judged
something else when the two were separate code)."""
from pad.gen.colour import from_oklab, lloyd, nearest, oklab
from pad.gen.palette import fit, interior, pick


def guide(u, c, n, s):
    """Null U, caption C and style-less caption N velocities -> the guided one. The style paragraph gets its own
    weight, as composable diffusion does per concept (Liu et al. 2022) and InstructPix2Pix per condition: null ->
    caption less style at cfg, then -> the whole caption at style_cfg. Dither followed its prompt at rho +0.24 this
    way, where one weight could not move it (TODO 169)."""
    return u + s.cfg * (n - u) + s.style_cfg * (c - n)


def make(fn, s, k, n, given=None):
    """FN(x, t_model, rows) -> velocity, as FlowDPMSolver calls it; S a config.Sampler; K display px per art px;
    N the palette size; GIVEN (b, m, 3) [-1, 1] candidates from the palette head, else the palette is fitted."""
    import torch
    import torch.nn.functional as F
    from iris3b.flow.solver import FlowDPMSolver

    class Projected(FlowDPMSolver):
        pal = soft = None

        def project(self, x0, t):
            """x0 onto the grid, and from t_fit onto the palette, which moves by Lloyd steps until t_freeze."""
            nat = F.avg_pool2d(x0, k)
            if t > s.t_fit:
                return F.interpolate(nat, scale_factor=k, mode="nearest")
            b, _, nh, nw = nat.shape
            flat = oklab(nat.permute(0, 2, 3, 1).reshape(b, -1, 3))
            img = flat.reshape(b, nh, nw, 3)
            if self.pal is None:
                if given is None:
                    self.pal = fit(img, n)
                else:
                    self.pal = oklab(given, 1e-6)
                    if self.pal.shape[1] > n:  # the head's candidates: the drawing picks n of them
                        self.pal = pick(fit(img.detach(), n), self.pal)
            elif t > s.t_freeze and (given is None or s.refine == "lloyd"):
                # straight-through: the rollout projects a detached x0, so a plain Lloyd mean would cut the palette
                # head off from the critics' pull after one step; the value is the Lloyd step, the gradient the head's
                moved = lloyd(interior(img), self.pal)
                self.pal = self.pal + (moved - self.pal).detach()
            nat = from_oklab(nearest(flat, self.pal)).reshape(b, nh, nw, 3).permute(0, 3, 1, 2)
            return F.interpolate(nat, scale_factor=k, mode="nearest")

        def rollout(self, z, cond, uncond):
            """FlowDPMSolver.sample (order 2, lower-order final) without its no_grad, the projection straight-through:
            the value is the projected x0, the gradient the model's own on the grid. self.soft is the last call's
            pooled x0 before the palette, which the trainer's orphan and near terms read."""
            grid, x, hist = self.time_grid(s.steps, s.shift), z, []
            for i in range(1, s.steps + 1):
                t0, t1 = grid[i - 1], grid[i]
                x0 = self._pred_x0(x, t0, cond, uncond).float()
                self.soft = F.avg_pool2d(x0, k)
                # a palette that carries a gradient (the head's, in training) keeps hard's graph: each palette colour
                # collects the pull on every pixel painted in it
                with torch.set_grad_enabled(given is not None and given.requires_grad):
                    hard = F.avg_pool2d(self.project(x0.detach(), t0), k)
                x0 = F.interpolate(self.soft - self.soft.detach() + hard, scale_factor=k, mode="nearest").to(x.dtype)
                hist.append((t0, x0))
                if min(i, 2, s.steps + 1 - i) == 1:
                    x = self._first_order(x, t0, t1, x0)
                else:
                    x = self._second_order(x, hist[-2], hist[-1], t1)
                hist = hist[-2:]
            return x

    return Projected(fn, cfg_scale=s.cfg, prediction="v", cfg_interval=s.cfg_t)

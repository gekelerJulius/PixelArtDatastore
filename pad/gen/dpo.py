"""Online preference tuning on the critics' verdicts (Diffusion-DPO, Wallace et al. 2023), in place of the pull.

todo/180's root cause: the pull's LoRA gradient is a surrogate. The snap and finish are straight-through, the trajectory
is detached at every call, the null and style-less guidance branches are cut, and only 2 of 25 calls are kept, so it
overstates every step. A step of 0.3 along it raises its critic and Adam's 1.0 lowers it. Here nothing differentiates
the sampler. Each G step draws M finished deploy images of the step's caption with no grad, each critic z-scores them
within the group (between-prompt spread is twice the within, best_of_m.py), and the summed vote picks a winner and a
loser. The loss is the flow-loss margin between the two against a frozen reference LoRA, at the step's t and noise."""


def rank(cr, fakes, rng):
    """FAKES [(1, 3, h, w)] one caption's finished draws -> (winner, loser, {critic: logits}). Each critic gets one
    vote per draw after z-scoring within the group, so no critic's logit scale decides alone."""
    import torch
    nats = [f[0] for f in fakes]
    with torch.no_grad():
        ls = {"sig": cr.sig_logit(nats, False),
              "pix": torch.stack([cr.pix_logit(cr.pix_crops([q], rng, 4)).mean() for q in nats]),
              "full": cr.full_logit(nats, rng)}
    z = sum((v - v.mean()) / (v.std() + 1e-6) for v in ls.values())
    return int(z.argmax()), int(z.argmin()), ls


class DPO:
    def __init__(self, t, names, lora):
        import torch
        sd = torch.load(t.dpo_ref)["lora"]  # the EMA the run starts from; a resume keeps the same reference
        self.t, self.lora = t, lora
        self.ref = [sd[n].float().cuda() for n in names]
        self.cur = [p.detach().clone() for p in lora]

    def park(self, dev):
        """To DEV beside the model, as distill.Teacher.park: on the card through a chunk's encode they OOM it."""
        self.ref, self.cur = [r.to(dev) for r in self.ref], [c.to(dev) for c in self.cur]

    def _mse(self, model, x, tt, eps, y):
        import torch.nn.functional as F

        from pad.gen import iris
        v = iris.forward(model, (1 - tt) * x + tt * eps, tt, y)
        return F.mse_loss(v.float(), eps - x)

    def backward(self, model, xw, xl, tt, eps, y):
        """Accumulate the DPO loss's gradient into the LoRA's .grad. XW / XL the winner / loser as display x."""
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            torch._foreach_copy_(self.cur, [p.detach() for p in self.lora])
            torch._foreach_copy_(self.lora, self.ref)
            r_w, r_l = (self._mse(model, x, tt, eps, y) for x in (xw, xl))
            torch._foreach_copy_(self.lora, self.cur)
        e_w, e_l = (self._mse(model, x, tt, eps, y) for x in (xw, xl))
        inside = -0.5 * self.t.dpo_beta * ((e_w - r_w) - (e_l - r_l))
        loss = -F.logsigmoid(inside)
        loss.backward()
        return {"dpo": float(loss), "dpo_in": float(inside), "dpo_gap": float(r_l - r_w)}

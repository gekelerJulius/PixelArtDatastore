"""Guidance distillation (Meng et al. 2023, stage 1), in place of the pull: the student's caption velocity alone is
trained onto the frozen teacher's guided one, so deploy draws at cfg 1 / style 1 what the teacher drew at
sampler.cfg / style_cfg. The target is exact - three no-grad teacher forwards at the step's own (x_t, t) - where the
pull's gradient was a surrogate cut four ways (todo/180), and nothing differentiates the sampler. The teacher is
Train.warm's EMA, the weights the student starts from, so the first step's loss is guidance's own size."""
from pad.gen import iris
from pad.gen.solver import guide


class Teacher:
    def __init__(self, t, names, lora):
        import torch
        sd = torch.load(t.warm)["lora"]  # a resume keeps the same teacher: warm is in the recipe
        self.s, self.lora = t.sampler, lora
        self.ref = [sd[n].float().cuda() for n in names]
        self.cur = [p.detach().clone() for p in lora]

    def park(self, dev):
        """To DEV beside the model: left on the card through a chunk's encode, these 0.85 GB OOM'd the 8 GB encoder."""
        self.ref, self.cur = [r.to(dev) for r in self.ref], [c.to(dev) for c in self.cur]

    def target(self, model, xt, tt, y, ny, yn):
        """-> the teacher's guided velocity at XT, TT for caption Y, null NY and style-less YN tokens, fp32."""
        import torch
        with torch.no_grad():
            torch._foreach_copy_(self.cur, [p.detach() for p in self.lora])
            torch._foreach_copy_(self.lora, self.ref)
            u, n, c = (iris.forward(model, xt, tt, z).float() for z in (ny, yn, y))
            torch._foreach_copy_(self.lora, self.cur)
        return guide(u, c, n, self.s)

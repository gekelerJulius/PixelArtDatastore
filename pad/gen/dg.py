"""Discriminator guidance (Kim et al. 2023, arXiv 2211.17091) on the deploy sampler: a real-vs-fake classifier on the
noisy state, whose log-odds gradient is the score the model is missing.

For an optimal d_t, d/(1-d) = p_data_t / p_model_t, so grad log p_data_t = s_model + grad logit d_t (DG's Theorem 1).
Iris is a v-predictor on x_t = (1-t) x0 + t eps, where v = -(x + t s) / (1-t), so a score correction c is a velocity
correction of -t/(1-t) c (Feng et al. 2025, arXiv 2502.02150, Remark A.2, in our t direction). Nothing here
differentiates the sampler: the gradient is of a classifier at one state, applied at every step, which is what
todo/180 found the pull could not do (its LoRA gradient ran through a detached trajectory, a straight-through snap
and 2 of 25 calls).

The classifier is a logistic regression per solver step on Iris's own image tokens at TAPS (mean and std over
tokens), with the LoRA and the caption in the trunk - FGM (arXiv 2410.19310) found the flow model's shallow tokens
the best discriminator features, and DRL (arXiv 2606.19162) a linear head on frozen features as good as an MLP and
better than training the backbone. A linear head is also Verine et al.'s (arXiv 2503.16117) answer in its simplest
form: their failure is an overfit discriminator whose logit oscillates between samples, so its gradient is wrong
where its value is right; a ridge-penalised linear map of smooth trunk features cannot oscillate. The deploy grid is
fixed (25 steps, shift 4), so one head per step needs no time conditioning."""
import functools

TAPS = (4, 8)   # 1-based trunk blocks; the gradient runs through the first TAPS[-1] of 24


class _Stop(Exception):
    pass


def feats(model, x, tm, y, mask):
    """X (b, 3, H, W) display, TM (b,) model time (1000 t), Y / MASK the caption rows -> (b, 4 x hidden) float32,
    the mean and std of the image tokens at each tap. The trunk stops at the last tap, so a gradient costs a third of
    a forward and backward rather than all of one."""
    import torch
    got = {}

    def hook(_m, _i, out, i):
        got[i] = out[0]
        if i == TAPS[-1]:
            raise _Stop

    hs = [model.blocks[i - 1].register_forward_hook(functools.partial(hook, i=i)) for i in TAPS]
    # one 496px scene's activations through 8 blocks OOM'd the card; the DiT reads .training only to pick this
    # policy. The hooks are gone before the backward recomputes the blocks, so _Stop is not raised again there.
    was = model.training, model.activation_checkpointing
    model.training, model.activation_checkpointing = torch.is_grad_enabled(), "full"
    try:
        with torch.autocast("cuda", torch.bfloat16):
            model(x.to(torch.bfloat16), tm, y, y_mask=mask)
    except _Stop:
        pass
    finally:
        for h in hs:
            h.remove()
        model.training, model.activation_checkpointing = was
    s = [got[i].float() for i in TAPS]
    return torch.cat([q.mean(1) for q in s] + [q.std(1) for q in s], 1)


def fit(X, lab, C=0.1):
    """(n, F) features, (n,) 1 = real -> (mu, sd, w, b) of a standardised logistic regression, numpy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=4000, C=C, class_weight="balanced").fit(sc.transform(X), lab)
    return sc.mean_, sc.scale_, lr.coef_[0], float(lr.intercept_[0])


class Guide:
    """The draw hook. PATH holds {"t": [grid t per head], "mu", "sd", "w": (S, F), "b": (S,)}, from probes/dg_noisy_gate.py.
    W scales the correction (1 is the theorem's)."""

    def __init__(self, path, w):
        import torch
        h = torch.load(path)
        self.t = torch.tensor(h["t"])
        self.mu, self.sd, self.wt, self.b = (torch.as_tensor(h[k]).float() for k in ("mu", "sd", "w", "b"))
        self.w, self.log = w, []

    def __call__(self, model, x, tm, y, mask, v, _ps=None):
        """Caption rows' state X at model time TM, guided velocity V -> V corrected. t = 1 is skipped: t/(1-t) is
        infinite there and both densities are the same Gaussian, so the head has nothing to say."""
        import torch
        t = float(tm[0]) / 1000
        if t >= 0.999:
            return v
        i = int((self.t - t).abs().argmin())
        if self.mu.device != x.device:
            self.mu, self.sd, self.wt, self.b = (q.to(x.device) for q in (self.mu, self.sd, self.wt, self.b))
        gs, ls = [], []
        with torch.enable_grad():
            for r in range(len(x)):  # one row at a time, with feats' checkpointing: four 496px scenes OOM'd the card
                xl = x[r:r + 1].detach().float().requires_grad_(True)
                f = feats(model, xl, tm[r:r + 1], y[r:r + 1], None if mask is None else mask[r:r + 1])
                logit = ((f - self.mu[i]) / self.sd[i]) @ self.wt[i] + self.b[i]
                gs.append(torch.autograd.grad(logit.sum(), xl)[0])
                ls.append(logit.detach())
        g, logit = torch.cat(gs), torch.cat(ls)
        self.log.append((round(t, 3), float(logit.mean()), float(g.norm() / g.numel() ** 0.5)))
        return v - self.w * t / (1 - t) * g

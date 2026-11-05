"""The generator's extra terms beside the flow loss, and how they are weighted into one LoRA gradient.

Each critic's gradient is taken on a detached leaf of the fake and handed back as (fake * gx).sum(), so its graph
is freed before the rollout's backward: with SigLIP's and the CNN's graphs alive through it, the first G step
peaked at 11.71 GB and every one after it OOMed. Every term is then scaled to w x the flow loss's gradient norm on
the LoRA (VQGAN's adaptive weight), so only its direction decides what the LoRA closes first."""
from pad.gen.excess import near_excess, orphan_excess


def terms(cr, fake, raw, real, cap, tpool, n, rng, extra):
    """-> {name: (weight, scalar whose LoRA gradient is the term's)} for this step's fake. FAKE the finished draw,
    RAW its pre-palette x0, REAL the row as the critics see it, CAP its caption, TPOOL[n] its caption vector."""
    import torch
    import torch.nn.functional as F
    t, out = cr.t, {}
    for name, w, f in (("orph", t.w_orph, orphan_excess), ("near", t.w_near, near_excess)):
        if w and (term := f(raw, fake.detach(), real[None])) is not None:
            out[name] = (w, term)
            extra[f"res_{name}"] = float(term.detach())
    if t.w_txt:  # a hinge: level with the real's own title match costs nothing
        tv = cr.text.vec(cap.split("\n\n")[0])
        with torch.no_grad():
            c_r = float(cr.sig.vec(real, False) @ tv)
        leaf = fake[0].detach().requires_grad_(True)
        c_f = cr.sig.vec(leaf, True) @ tv
        extra["txt_gap"] = c_r - float(c_f)
        if float(c_f) < c_r:
            out["txt"] = (t.w_txt, (fake[0] * torch.autograd.grad(-c_f, leaf)[0]).sum())
    # non-saturating, so a critic that is sure still ranks
    leaf = fake[0].detach().requires_grad_(True)
    mat_on = t.w_mat and cr.gate("mat") > 0
    # PULL_CROPS: a crop per 4 x 64^2 px, 4 to 16, so a big scene is not judged on 4 crops of its sky
    nq = min(16, max(4, round(leaf.shape[1] * leaf.shape[2] / (4 * 64 ** 2)))) if t.pull_crops else 4
    for k, w, f in (("sig", t.w_sig, lambda q: cr.sig_logit([q], True, True)),
                    ("pix", t.w_pix, lambda q: (cr.pix_logit(cr.pix_crops([q], rng, nq)), None)),
                    ("col", t.w_col, lambda q: (cr.col_logit([q]), None)),
                    ("full", t.w_full, lambda q: (cr.full_logit([q], rng), None))):
        sig_for_mat = k == "sig" and mat_on  # the SigLIP forward mat reads, even with w_sig 0
        if not w and not sig_for_mat:  # a critic at weight 0 keeps training as a monitor with no pull (todo/180)
            continue
        if (w and cr.gate(k) > 0) or sig_for_mat:
            lg, pooled = f(cr.aug([leaf])[0])
            ks = [(k, w, lg)] if w and cr.gate(k) > 0 else []
            if k == "sig" and mat_on:  # one SigLIP forward serves both, a backward each
                tw = tpool[int(rng.integers(len(tpool)))]
                ks.append(("mat", t.w_mat, cr.mat_logit(pooled, tpool[n][None], tw[None])))
            for m, (kk, ww, lgt) in enumerate(ks):
                term = F.softplus(-lgt).mean()
                gx = torch.autograd.grad(term, leaf, retain_graph=m < len(ks) - 1)[0]
                out[kk] = (ww * cr.gate(kk), (fake[0] * gx).sum())
                extra[f"g_{kk}"] = float(term)
    return out


def weigh(lora, advs, head, state, extra):
    """After the flow loss's backward: LORA's .grad becomes it plus each term at lam = w x |flow grad| / |term grad|.
    -> the head's share of the critics' pull at the same lams (one list per HEAD parameter), or None without a head.
    Every 4th G step also logs cos between the sig / pix pulls and the flow (m) and sig (s) gradients (owner,
    2026-10-31: do the pulls overlap or compete?) - bf16, as the LoRA's 106M parameters are 423 MB a copy in fp32."""
    import torch
    gm = [p.grad.clone() for p in lora]
    nm = torch.stack(torch._foreach_norm(gm)).norm()
    # counted in G steps: they fall on one step residue mod 4, so step % 4 could read none
    state["g_n"] = state.get("g_n", 0) + 1
    seen = {"m": [g.to(torch.bfloat16) for g in gm]} if state["g_n"] % 4 == 0 else None
    hg = None
    if head is not None:
        head.zero_grad(set_to_none=True)
        hg = [torch.zeros_like(q) for q in head.parameters()]
    for j, (name, (w, term)) in enumerate(advs.items()):
        for p in lora:  # adapters the rollout's kept steps never reach stay zero, not None
            p.grad.zero_()
        term.backward(retain_graph=j < len(advs) - 1)  # the terms share the rollout's graph
        gn = torch.stack(torch._foreach_norm([p.grad for p in lora])).norm()
        lam = w * nm / (gn + 1e-12)
        if seen is not None and name in ("sig", "pix"):
            for o, og in seen.items():
                dot = sum(torch.vdot(p.grad.flatten().float(), q.flatten().float()) for p, q in zip(lora, og))
                on = torch.stack(torch._foreach_norm(og)).norm()
                extra[f"cos_{name[0]}{o}"] = float(dot / (gn * on + 1e-12))
            if name == "sig":
                seen["s"] = [p.grad.to(torch.bfloat16) for p in lora]
        torch._foreach_add_(gm, [p.grad for p in lora], alpha=float(lam))
        if head is not None:
            for h, q in zip(hg, head.parameters()):
                if q.grad is not None:
                    h.add_(q.grad, alpha=float(lam))
            head.zero_grad(set_to_none=True)
        extra[f"lam_{name}"] = float(lam)
    for p, m in zip(lora, gm):
        p.grad.copy_(m)
    return hg

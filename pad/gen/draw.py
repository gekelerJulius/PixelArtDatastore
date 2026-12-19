"""Draw a prompt set with a trained LoRA: Iris + adapter -> the projected sampler (pad.gen.solver) -> finish.
Writes OUT/samples.npz, read by probes/bench.py: the images under the arm name ("pal" for a fitted palette, "given"
for the head's, the keys every earlier bench used), the unfinished ones as raw_<arm>, jobs (prompt, seed) and cfg."""
import json
import os
import time

import numpy as np

from pad import util
from pad.gen import config, iris
from pad.gen.finish import finish, hold_dither
from pad.gen.palette import budget, pal_head
from pad.gen.solver import guide, make

NATIVE = 128   # art pixels a side for a prompt given without its canvas
SAVE_S = 600   # partial.npz interval: a 4-seed run once kept nothing on disk for its first hour


def stack(imgs):
    """One array when every image shares a size, else an object array (load with allow_pickle)."""
    if len({a.shape for a in imgs}) == 1:
        return np.stack(imgs)
    out = np.empty(len(imgs), object)
    out[:] = imgs
    return out


def prompts(path):
    """-> (captions, [(h, w)] native canvases). [caption, h, w] entries draw each prompt at its real image's size,
    so a critic comparing them with the reals cannot win on the canvas alone."""
    with open(path) as f:
        p = json.load(f)
    return [c if isinstance(c, str) else c[0] for c in p], [(NATIVE, NATIVE) if isinstance(c, str) else tuple(c[1:]) for c in p]


def _encode(enc, texts):
    """-> (y, mask) padded to one length, bf16 on the CPU. 8 at a time: 64 long captions in one call OOM'd the
    encoder, and only a batch's rows go to the card."""
    import torch
    import torch.nn.functional as F
    es = [(e.embeddings.to("cpu", torch.bfloat16), e.mask.cpu())
          for e in (enc.encode(texts[i:i + 8]) for i in range(0, len(texts), 8))]
    L = max(m.shape[1] for _, m in es)
    y = torch.cat([F.pad(e, (0, 0) * (e.dim() - 2) + (0, L - m.shape[1])) for e, m in es])
    return y, torch.cat([F.pad(m, (0, L - m.shape[1])) for _, m in es])


def generate(d, lora, prompt_file, out, hook=None):
    """D a config.Draw. -> {arm: [image per job]}, jobs. HOOK(model, x, t_model, y, mask, v, prompts) -> v sees the
    caption rows' state and guided velocity at every call (default: discriminator guidance when d.dg is set)."""
    import torch
    import torch.nn.functional as F
    s, k = d.sampler, d.k
    caps, sizes = prompts(prompt_file)
    cfg = iris.config()
    enc = iris.encoder(cfg)
    y, ym = _encode(enc, caps + [p.rsplit("\n\n", 1)[0] for p in caps])  # second half: less the style paragraph
    (y, ys), (ym, yms) = y.chunk(2), ym.chunk(2)
    nl = enc.null("")
    ny, nm = nl.embeddings.cuda().to(torch.bfloat16), nl.mask.cuda()
    del enc, nl
    torch.cuda.empty_cache()
    ck = torch.load(lora)
    model = iris.add_lora(iris.load(cfg, d.quant), iris.rank_of(ck["lora"]),
                          {k_: v.to(torch.bfloat16) for k_, v in ck["lora"].items()}).to(torch.bfloat16).eval()
    heads = None
    if d.palette == "head":  # each prompt's candidates, off the same pooled text states the trainer gave the head
        hd = pal_head().cuda()
        hd.load_state_dict(ck["palhead"])  # raw: under EMA the LoRA's average lags the head ~100 steps
        with torch.no_grad():
            heads = torch.tanh(hd(torch.stack([y[p][ym[p].bool()].float().mean((0, 1)) for p in range(len(caps))]).cuda()))
    del ck
    arm = "given" if heads is not None else "pal"
    if hook is None and d.dg:
        from pad.gen.dg import Guide
        hook = Guide(d.dg, d.dg_w)

    jobs = [(p, sd) for sd in range(d.seeds) for p in range(len(caps))]
    os.makedirs(out, exist_ok=True)
    part, got = f"{out}/partial.npz", {}
    if os.path.exists(part):
        z = np.load(part, allow_pickle=True)
        got = {tuple(map(int, j)): {a: z[a][i] for a in (arm, f"raw_{arm}")} for i, j in enumerate(z["jobs"])}
    todo = [j for j in jobs if j not in got]
    # a batch's rows share one canvas and one colour budget; prompts that agree on both share a batch too. One
    # prompt per batch drew a seeds=1 set one image a forward, and eager int8 dispatch left the card ~70% idle
    by = {}
    for j in todo:
        by.setdefault((sizes[j[0]], budget(caps[j[0]], s)), []).append(j)
    groups = [g[i:i + d.seed_batch] for g in by.values() for i in range(0, len(g), d.seed_batch)]
    t_save = time.time()
    while groups:
        js = groups.pop(0)
        b, ps = len(js), [p for p, _ in js]
        nh, nw = sizes[ps[0]]
        z = torch.stack([torch.randn(3, nh * k, nw * k, generator=torch.Generator("cuda").manual_seed(1000 * sd + p),
                                     device="cuda") for p, sd in js])
        cond, mask = y[ps].cuda(), ym[ps].cuda()

        def fn(x, tm, yy, mask=mask, b=b, ps=ps):
            def fwd(x, tm, yy, m):
                return model(x.to(torch.bfloat16), tm, yy, y_mask=m).x.float()
            if x.shape[0] == b:  # guidance off (t outside cfg_t): the solver sends the caption rows only
                v = fwd(x, tm, yy, mask)
                return v if hook is None else hook(model, x, tm, yy, mask, v, ps)
            # a third row, the caption less its style; the solver still mixes two, so both come back as the mix
            v = fwd(torch.cat([x, x[b:]]), torch.cat([tm, tm[b:]]), torch.cat([yy, ys[ps].cuda()]),
                    torch.cat([nm.expand(b, -1), mask, yms[ps].cuda()]))
            g = guide(*v.chunk(3), s)
            if hook is not None:
                g = hook(model, x[b:], tm[b:], yy[b:], mask, g, ps)
            return torch.cat([g, g])

        sol = make(fn, s, k, budget(caps[ps[0]], s), None if heads is None else heads[ps])
        try:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                x = sol.rollout(z, cond, ny.expand(b, *ny.shape[1:])).float()
        except torch.OutOfMemoryError:
            # four 496x496 canvases at k 2 ran out by 20 MB beside a desktop and killed a 2h chunk; each image's noise
            # is seeded by its own (prompt, seed), so the halves draw the same images
            if b == 1:
                raise
            groups[:0] = [js[:b // 2], js[b // 2:]]
            x = None
        if x is None:  # out here, so the traceback's tensors are already released
            torch.cuda.empty_cache()
            print(f"OOM at {b} x {nw}x{nh}, split", flush=True)
            continue
        raw = ((F.avg_pool2d(x, k).clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for j, r in zip(js, raw):
            got[j] = {arm: finish(r, s, hold_dither(caps[j[0]], s)), f"raw_{arm}": r}
        dg = getattr(hook, "log", None)  # (t, head logit, rms gradient) of the last call: the head should rise
        print(f"{len(got)}/{len(jobs)} prompts x seeds  smi {util.smi()}" + (f"  dg {dg[-1]}" if dg else ""), flush=True)
        if time.time() - t_save > SAVE_S:
            done = [j for j in jobs if j in got]
            np.savez(part, **{a: stack([got[j][a] for j in done]) for a in (arm, f"raw_{arm}")}, jobs=np.array(done))
            t_save = time.time()
    res = {a: [got[j][a] for j in jobs] for a in (arm, f"raw_{arm}")}
    meta = {**config.as_dict(d), "lora": lora, "prompts": prompt_file}
    np.savez_compressed(f"{out}/samples.npz", **{a: stack(v) for a, v in res.items()}, jobs=np.array(jobs),
                        cfg=json.dumps(meta))
    if dg := getattr(hook, "log", None):  # every call's (t, logit, grad rms): the guidance strength is tuned on how far the head's logit moves
        json.dump(dg, open(f"{out}/dg_log.json", "w"))
    if os.path.exists(part):
        os.remove(part)
    return res, jobs

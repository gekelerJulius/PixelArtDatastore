"""PixelDiT full fine-tune under Iris h18's DUO recipe (TODO 184; owner, 2026-11-01: "give it the working and winning DUO
setup with all critics and loss terms").

Plain flow took Iris to tmu1 (scene128 pixel 0.690, SigLIP 0.923) and no further; the critics took it to h18 (0.695,
0.607). So PixelDiT, which zero-shot already ties h18 on R@1 and loses only on the critics, gets the critics' terms
from the start, warm from probes/pixeldit_ft's flow checkpoint. Every term is iris_caption's DUO at chain12.sh's h18
settings: the deploy draw (here pixeldit_draw's: DPM-Solver++ 25 steps, CFG 4.5, BOX by k, snap + finish) with
gradient through ADT_K random solver calls whose inputs are stopped, judged by a SigLIP2-token critic and a ResNet-18
crop critic (each controlled into DUO_ACC by its own accuracy, R1 on the pixel reals), a prompt-matching critic
(W_MAT), the SigLIP title hinge (W_TXT), the orphan and near-colour excesses (W_ORPH, W_NEAR), and flow MSE on the
real batch underneath. The critics start fresh, as Iris's did; the matching critic's text branch reads Gemma's 2304-d
states anyway, not Qwen's 2560. h18's own (CRIT=crit_18.0h.pt) ran 1 h: already right about PixelDiT's fakes, the
controller trained them in 1% of log lines (Iris's pixel critic 23%), and vs zero-shot siglip -0.043 but pixel +0.055
[+0.023, +0.087], flat fills mottled. Not a frozen judge being gamed: their accuracy rose 0.84 -> 0.91, and a gamed
critic's falls, which restarts its training. One hour may just be short; the 1 h benches of both starts decide.

Two changes forced by 1.3B trainable weights instead of a 106M LoRA:
* Adaptive weights read the final layer, as VQGAN's own does (Esser et al. 2021), not the whole parameter set: a
  per-term gradient copy of all weights is 2.6 GB a term, past the card.
* EMA on the host in fp32 (5.2 GB of RAM), every 4th step at EMA^4, over the ~17 min window Iris's covered: checkpoints' "model" is the EMA, as
  Iris's "lora" was, so a draw reads the average; "raw" carries the live weights for a resume.

    ./gpu-job.sh pd-duo env PYTHONPATH=. .venv/bin/python -m probes.pixeldit_duo OUT_DIR   # resumes OUT_DIR/last.pt
"""
import math
import os
import sys
import time
import traceback

import numpy as np

from probes.pixeldit_ft import B, CLIP, DROP, EVAL_S, EVAL_SIG, LR, MIX, N_EV, N_TEXT, SHIFT, enlarge, text_cache, weights

WARM = os.environ.get("WARM", "scratchpad/pixeldit_ft/full/last.pt")
CRIT = os.environ.get("CRIT", "")
TRAIN_S = float(os.environ.get("TRAIN_S", "inf"))
W_SIG, W_PIX, W_MAT, W_TXT, W_ORPH, W_NEAR = (float(os.environ.get(k, d)) for k, d in (
    ("W_SIG", "1.0"), ("W_PIX", "1.0"), ("W_MAT", "0.3"), ("W_TXT", "0.3"), ("W_ORPH", "0.3"), ("W_NEAR", "0.3")))
# a whole-image colour critic: SigLIP is weak on hue and the pixel critic sees 64 px crops, where a flat green field is
# locally fine, so 8 h of DUO drifted 93 of 128 scene128 draws onto one green hue that 4 of 128 reals have (KID 0.031
# at 4 h -> 0.120 at 8 h). A linear probe on a 512-bin colour histogram told reals from every checkpoint at AUC
# 0.89-0.97 against Iris h18's 0.73 (probes/col_auc.py, TODO 184): the tell was there and nothing was reading it.
W_COL = float(os.environ.get("W_COL", "1.0"))
# and a whole-image ResNet beside the 64 px crop one: Iris's natives were 64-192 px, where 4 crops cover the drawing,
# but PixelDiT's scenes run to 512, where a crop is 2% of it and nothing judged composition. At 2x NEAREST, not the
# crops' 4x (a 512 native would be 2048^2): the stem still reads every pixel and the crop critic keeps the detail.
W_FULL = float(os.environ.get("W_FULL", "1.0"))
# the owner's taste model as a hinge up to the paired real's score, never past it, so it is a parity term and not a
# reward: the bench's frozen pref ridge scored zero-shot 3.83 against the reals' 3.85, and DUO 3.38 after one hour and
# 2.66 at 8 h, while pixel and siglip improved - landscapes flattened into colour bands and no critic bought the detail
# back (TODO 184). The adaptive weight scales every term to its W times the MSE gradient, so 0.3 (the title hinge's)
# is a nudge beside each critic's 1.0, as the owner asked: it must not dominate the flow loss or the critics.
W_PREF = float(os.environ.get("W_PREF", "0.3"))
PREF_PKL = "scratchpad/scene128/pref_model.pkl"
ADT_K, ADT_G = int(os.environ.get("ADT_K", "2")), 2
# a critic-only spell before the generator hears them: fresh critics have nothing to say (VQGAN's disc_start). Iris's
# was 500 (ADT_DWARM); here a critic-only step is a ~7 s draw, and duo_gate already mutes a critic at chance, so 200 (~25 min)
DWARM = int(os.environ.get("DWARM", "200"))
# Iris's 0.9995 averaged ~2,000 steps, ~17 min of its run; at ~11 s a step the same window here is ~100 steps
EMA = 0.99
# reals are snapped at the fakes' largest budget (iris_palsample DEPLOY RICH 128), not iris_caption's 64: 48 of scene128's
# 128 prompts say "rich palette" (their reals' median is 213 colours) and draw at 128, so a 64 cap on the reals made
# "more colours" a fake tell on 38% of rows that no update could remove (TODO 184)
D_LR, PIX_LR, R1_PIX, NCOL_CAP = 2e-4, 1e-4, 0.1, 128
DUO_B, DUO_DSTEPS, DUO_REPLAY, DUO_CROP, PIX_CHUNK = 8, 2, 512, 64, 16
DUO_ACC, SIG_LAYERS = (0.6, 0.8), (8, 16, 24)


def col_hist(nat, bins=8):
    """(3, h, w) in [-1, 1] -> sqrt of its soft bins^3 RGB histogram: triangular weights to the two nearest centres per
    channel, so it is differentiable and reads only colours the image has (no resize before it)."""
    import torch
    c = torch.linspace(-1, 1, bins, device=nat.device)
    w = (1 - (nat.reshape(3, 1, -1) - c[:, None]).abs() * (bins - 1) / 2).clamp(min=0)  # (3, bins, n)
    h = torch.einsum("an,bn,cn->abc", w[0], w[1], w[2]).flatten() / w.shape[-1]
    return (h + 1e-8).sqrt()


def lum_hist(nat):
    """(3, h, w) in [-1, 1] -> sqrt of soft histograms of Oklab L (32 bins) and of |L step| between neighbours (16):
    value structure with the hue gone. On scene128 it adds to the colour histogram, AUC 0.870 -> 0.901 at 4 h (Iris
    h18 0.734 -> 0.778), where reject.STATS add <= 0.007 to both together (probes/tell_census.py, TODO 184)."""
    import torch

    from probes.pixcolor import oklab
    L = oklab(nat.permute(1, 2, 0), 1e-4)[..., 0]
    d = torch.cat([(L[1:] - L[:-1]).abs().flatten(), (L[:, 1:] - L[:, :-1]).abs().flatten()])

    def soft(v, hi, bins):
        c = torch.linspace(0, hi, bins, device=v.device)
        return (1 - (v[None] - c[:, None]).abs() * (bins - 1) / hi).clamp(min=0).mean(1)
    return (torch.cat([soft(L.flatten(), 1.0, 32), soft(d, 0.5, 16)]) + 1e-8).sqrt()


def solve(sol, x, steps, shift):
    """DPM_Solver.sample(x, steps, order=2, skip_type="time_uniform_flow", method="multistep", flow_shift=shift), the
    draw's sampler, without the no_grad sample() wraps it in: that would cut every call the rollout keeps."""
    ns = sol.noise_schedule
    ts = sol.get_time_steps(skip_type="time_uniform_flow", t_T=ns.T, t_0=1.0 / ns.total_N, N=steps, device=x.device, shift=shift)
    tp, mp = [ts[0]], [sol.model_fn(x, ts[0])]
    for i in range(1, steps + 1):  # lower_order_final: first order on the last step, as on the first
        x = sol.multistep_dpm_solver_update(x, mp, tp, ts[i], min(2, i, steps + 1 - i))
        tp, mp = (tp + [ts[i]])[-2:], mp[-2:]
        if i < steps:  # nor does sample() evaluate the model after the last step
            mp = (mp + [sol.model_fn(x, ts[i])])[-2:]
    return x


def main(out):
    import torch
    import torch.nn.functional as F

    from pad import util
    from probes import pixeldit_draw as pd
    from probes import student as s
    from probes.iris_caption import Up4, near_excess, orphan_excess
    from probes.pixeldit_fullft_mem import checkpointed
    os.environ.setdefault("PRESET", "deploy")  # read on import: the finish the bench's _fin arms use
    from probes import iris_palsample as ps
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    os.makedirs(out, exist_ok=True)
    rs = s.rows()
    near = s.near_hold([r[0] for r in rs[:s.N_EVAL]])
    train = [i for i in range(s.N_EVAL, len(rs)) if rs[i][0] not in near]
    idx = list(range(N_EV)) + sorted(np.random.default_rng(0).choice(train, size=min(N_TEXT, len(train)), replace=False).tolist())
    emb, mask, null, _ = text_cache(rs, idx, dev)  # pixeldit_ft's cache: same rows, same order
    config, _, _, model = pd.load(dev, text=False)
    checkpointed(model.core.patch_blocks, compiled=True)
    checkpointed(model.core.pixel_blocks, compiled=True)
    pd.fast(model.core)
    model.train()
    params = list(model.parameters())
    last = [p for n, p in model.named_parameters() if "final_layer" in n]
    assert last, "no final_layer: the adaptive weights read it"
    caches = [m for m in model.modules() if hasattr(m, "_pos_cache")]
    from torchao.optim import AdamW8bit
    opt = AdamW8bit(params, lr=LR, weight_decay=0.0, bf16_stochastic_round=True)

    # the critics, built as iris_caption's DUO builds them
    from probes.pix_adv import REPO, Sig
    sn = torch.nn.utils.parametrizations.spectral_norm
    sig = Sig(dev)
    if W_PREF:
        import pickle

        from probes import bench
        with open(PREF_PKL, "rb") as fh:
            pref_w, _ = bench.taste_dir(pickle.load(fh))
        pref_u = F.normalize(torch.from_numpy(pref_w).to(dev), dim=0)  # info's pref_gap x |w| is the score gap
    disc = torch.nn.ModuleDict({"sig": torch.nn.ModuleList(torch.nn.Sequential(
        sn(torch.nn.Conv1d(1152, 128, 1)), torch.nn.LeakyReLU(0.2),
        sn(torch.nn.Conv1d(128, 128, 9, padding=4)), torch.nn.LeakyReLU(0.2),
        sn(torch.nn.Conv1d(128, 1, 1))) for _ in SIG_LAYERS), "pix": Up4("resnet18.tv_in1k"), "full": Up4("resnet18.tv_in1k", 2),
        "col": torch.nn.Sequential(sn(torch.nn.Linear(512 + 48, 256)), torch.nn.LeakyReLU(0.2), sn(torch.nn.Linear(256, 1)))}).to(dev)
    mat = torch.nn.ModuleDict({k: torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, 512), torch.nn.GELU(),
                                                      torch.nn.Linear(512, 256)) for k, d in (("img", 1152), ("txt", 2304))}).to(dev)
    mat.scale = torch.nn.Parameter(torch.tensor(10.0, device=dev))
    pre = ("pix.m.", "full.m.")  # the pretrained backbones' slower rate
    d_opt = torch.optim.Adam([{"params": [p for k, p in disc.named_parameters() if not k.startswith(pre)]},
                              {"params": [p for k, p in disc.named_parameters() if k.startswith(pre)], "lr": PIX_LR}],
                             lr=D_LR, betas=(0.5, 0.999))
    m_opt = torch.optim.Adam(mat.parameters(), lr=D_LR, betas=(0.5, 0.999))
    from functools import lru_cache

    from transformers import AutoModel, AutoTokenizer
    txt_m = AutoModel.from_pretrained(REPO).text_model.eval().requires_grad_(False)  # CPU: ~0.1 s a title
    txt_tok = AutoTokenizer.from_pretrained(REPO)

    @lru_cache(8192)
    def title_vec(title):
        with torch.no_grad():
            b = txt_tok([title], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            return F.normalize(txt_m(**b).pooler_output.float(), dim=-1)[0].to(dev)

    st = {"step": 0, "train_s": 0.0, "best": math.inf, "evals": {}, "d_steps": 0}
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cpu", weights_only=False)
        src, st = ck["raw"], ck["state"]
        if disc.load_state_dict(ck["disc"], strict=False).missing_keys:  # a run from before the colour critic
            print("new critics, fresh critic moments:", sorted({k.split(".")[0] for k in disc.state_dict() if k not in ck["disc"]}), flush=True)
        else:
            d_opt.load_state_dict(ck["d_opt"])
        mat.load_state_dict(ck["mat"])
        m_opt.load_state_dict(ck["m_opt"])
        opt.load_state_dict(ck["opt"])
        ema_src = ck["model"]
        print(f"resumed at step {st['step']}, {st['train_s'] / 3600:.2f} h", flush=True)
    else:
        ck = torch.load(WARM, map_location="cpu", weights_only=False)
        src = ema_src = ck["model"]
        opt.load_state_dict(ck["opt"])  # the flow run's moments: same weights, so they carry over
        st["duo_acc"] = {"sig": 0.5, "pix": 0.5, "mat": 0.5}
        if CRIT:
            c = torch.load(CRIT, map_location="cpu", weights_only=False)
            disc.load_state_dict(c["disc"], strict=False)
            mine = mat.state_dict()
            mat.load_state_dict({k: v for k, v in c["mat"].items() if mine[k].shape == v.shape}, strict=False)
            st["duo_acc"].update(sig=c["state"]["duo_acc"]["sig"], pix=c["state"]["duo_acc"]["pix"])
        st["duo_orph"] = {"f": None, "r": None}
        print(f"warm from {WARM} (flow step {ck['state']['step']}), critics from {CRIT or 'scratch'}", flush=True)
    with torch.no_grad():
        for n, v in model.state_dict().items():
            v.copy_(src[n.replace(".blk.", ".")])
    keys = [n.replace(".blk.", ".") for n, _ in model.named_parameters()]
    ema = [ema_src[k].float().clone() for k in keys]
    del ck, src, ema_src
    duo_acc = st["duo_acc"]
    duo_acc.setdefault("col", 0.5)
    duo_acc.setdefault("full", 0.5)
    replay, replay_t, snapped = [], [], {}

    def canvas(j, area):
        return pd.size(*rs[idx[j]][1].shape[:2], area=area)

    def item(j, area):
        return torch.from_numpy(enlarge(rs[idx[j]][1], *canvas(j, area)))[None].to(dev)

    def text(js):
        return torch.stack([null if j is None else torch.from_numpy(np.asarray(emb[j])).view(torch.bfloat16)
                            for j in js]).to(dev)[:, None]

    def tvec(j):  # W_MAT's caption vector: the token mean of the generator's own text states over the real tokens
        m = torch.from_numpy(mask[j]).to(dev).bool()
        return torch.from_numpy(np.asarray(emb[j])).view(torch.bfloat16).to(dev)[m].float().mean(0)

    def net(z, t, y):
        for m in caches:  # one sin-cos map per canvas shape, never evicted (pixeldit_ft)
            m._pos_cache.clear()
        with torch.autocast("cuda", torch.bfloat16):
            return model(z.to(torch.bfloat16), t, y)["x"].float()

    buckets = {}
    for area in (pd.AREA_HI, pd.AREA_LO):
        for j in range(N_EV, len(idx)):
            buckets.setdefault((area, canvas(j, area)[1:]), []).append(j)

    def mat_logit(pooled, t, tw):
        i = F.normalize(mat["img"](pooled), dim=-1)
        return mat.scale * ((i * F.normalize(mat["txt"](t), dim=-1)).sum(-1) - (i * F.normalize(mat["txt"](tw), dim=-1)).sum(-1))

    def sig_vec(nat, grad):
        with torch.autocast("cuda", torch.bfloat16), torch.set_grad_enabled(grad):
            return F.normalize(sig.m(pixel_values=sig.prep(nat.permute(1, 2, 0))).pooler_output.float(), dim=-1)[0]

    def sig_logit(nats, grad):
        px = torch.cat([sig.prep(n.permute(1, 2, 0)) for n in nats])
        with torch.autocast("cuda", torch.bfloat16), torch.set_grad_enabled(grad):
            o = sig.m(pixel_values=px, output_hidden_states=True)
        with torch.autocast("cuda", torch.bfloat16):
            ls = sum(h(o.hidden_states[i].transpose(1, 2)).float().mean((1, 2)) for h, i in zip(disc["sig"], SIG_LAYERS))
        return ls, o.pooler_output.float()

    def pix_crops(nats, rng, n):
        out_ = []
        for nat in nats:
            c = min(DUO_CROP, *nat.shape[1:])
            for _ in range(n):
                y0, x0 = rng.integers(nat.shape[1] - c + 1), rng.integers(nat.shape[2] - c + 1)
                q = torch.rot90(nat[:, y0:y0 + c, x0:x0 + c], int(rng.integers(4)), (1, 2))
                out_.append(q.flip(2) if rng.random() < 0.5 else q)
        return out_

    def pix_logit(crops):
        with torch.autocast("cuda", torch.bfloat16):
            return torch.cat([disc["pix"](q[None]) for q in crops]).float()[:, 0] if len({q.shape for q in crops}) > 1 \
                else disc["pix"](torch.stack(crops)).float()[:, 0]

    def full_logit(nats, rng):
        """One forward per image (the shapes differ), each flipped at random; no rot90: a scene on its side is not a
        scene the reals have."""
        with torch.autocast("cuda", torch.bfloat16):
            return torch.cat([disc["full"]((n.flip(2) if rng.random() < 0.5 else n)[None]) for n in nats]).float()[:, 0]

    def col_logit(nats):
        return disc["col"](torch.stack([torch.cat([col_hist(n), lum_hist(n)]) for n in nats]))[:, 0]

    def orphans(nat):
        a = F.pad(nat, (1, 1, 1, 1), mode="replicate")
        d = lambda b: (b - nat).abs().amax(1) > 1e-3  # noqa: E731
        return float((d(a[..., :-2, 1:-1]) & d(a[..., 2:, 1:-1]) & d(a[..., 1:-1, :-2]) & d(a[..., 1:-1, 2:])).float().mean())

    def duo_n(k):
        a = duo_acc[k]
        return 0 if a > DUO_ACC[1] else 2 * DUO_DSTEPS if a < DUO_ACC[0] else DUO_DSTEPS

    def duo_gate(k):
        return min(max((duo_acc[k] - 0.5) / (DUO_ACC[0] - 0.5), 0.0), 1.0)

    def real_nat(j):
        """Row j as the critics see it: native, k-means snapped past NCOL_CAP colours as iris_caption's real_nat."""
        a = snapped.get(j, np.ascontiguousarray(rs[idx[j]][1][..., :3]))
        x = torch.from_numpy(a).to(dev).permute(2, 0, 1).float() / 127.5 - 1
        if j not in snapped and len(np.unique(a.reshape(-1, 3), axis=0)) > NCOL_CAP:
            x = ((s.snap(x, NCOL_CAP) + 1) * 127.5).round().clamp(0, 255)
            snapped[j] = x.byte().permute(1, 2, 0).cpu().numpy()
            x = x / 127.5 - 1
        return x

    def rollout(j, area, grad, rng):
        """Row j's deploy draw -> (finished native (1, 3, h, w), straight-through to its pre-palette BOX reduction).
        DPM-Solver++(2M)'s own loop (DPM_Solver.sample runs it under no_grad, which would cut every kept call), with
        ADT_K random calls keeping their gradient on the caption row; the network input is stopped, so a kept call's
        pull on the draw is the solver's coefficient on it and nothing compounds through the chain (iris_caption's
        rollout). The unconditional row never carries a gradient: it cost Iris's run 12 OOMs in ~180 steps."""
        from diffusion.model.flow_dpm import DPMS
        k, H, W = canvas(j, area)
        h, w = rs[idx[j]][1].shape[:2]
        keep = set(rng.choice(pd.STEPS, ADT_K, replace=False).tolist()) if grad else set()
        call = [0]

        def fn(z, t, y, **_):  # [uncond, cond] under CFG, as model_wrapper stacks them; cond alone at t = 1, where
            out = []           # interval_guidance's open interval turns guidance off
            if call[0] not in keep:  # both rows in one pass where neither keeps a graph
                call[0] += 1
                with torch.no_grad():
                    return net(z, t, y)
            if len(z) > 1:
                with torch.no_grad():
                    out.append(net(z[:1], t[:1], y[:1]))
            out.append(net(z[-1:].detach(), t[-1:], y[-1:]))
            call[0] += 1
            return torch.cat(out)

        sol = DPMS(fn, condition=text([j]), uncondition=text([None]), cfg_scale=pd.CFG, model_type="flow",
                   schedule="FLOW", interval_guidance=[0, 1])
        t0, l0 = (H - h * k) // 2, (W - w * k) // 2
        cap = rs[idx[j]][2]
        if pd.PROJ:  # the deploy draw's projection, straight-through (pixeldit_draw.Project)
            sol.correcting_x0_fn = pd.Project(k, t0, l0, h, w, ps.budget(cap))
        x = torch.randn(1, 3, H, W, device=dev, generator=torch.Generator(dev).manual_seed(int(rng.integers(2 ** 31))))
        x = solve(sol, x, pd.STEPS, config.scheduler.flow_shift)
        nat = F.avg_pool2d(x[:, :, t0:t0 + h * k, l0:l0 + w * k].clamp(-1, 1), k)
        with torch.no_grad():
            u8 = ((s.snap(nat[0], ps.budget(cap)) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            hold = ps.DITHER_HOLD == "all" or ps.DITHER_HOLD == "1" and "dither" in cap.lower()
            fin = torch.from_numpy(ps.finish(u8, hold)).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1
        return nat + (fin - nat).detach(), nat

    def duo_d(fake, j, rng):
        """iris_caption.duo_d: each critic's own step count on the newest fake plus replay against random training
        reals; the controller reads the first pass on the newest fake and fresh reals only."""
        replay.append(fake[0].detach().cpu())
        replay_t.append(tvec(j))
        del replay[:-DUO_REPLAY], replay_t[:-DUO_REPLAY]
        n = {k: duo_n(k) for k in duo_acc}
        res = {f"n_{k}": v for k, v in n.items()}
        for it in range(max(1, *n.values())):
            old = rng.choice(len(replay) - 1, min(len(replay) - 1, DUO_B - 1), replace=False) if len(replay) > 1 else []
            fs = [fake[0].detach()] + [replay[i].to(dev) for i in old]
            ri = rng.integers(N_EV, len(idx), size=len(fs))
            rr = [real_nat(i) for i in ri]
            d_opt.zero_grad(set_to_none=True)
            terms = []
            if it < n["pix"] or it == 0:
                cf, cr = pix_crops(fs, rng, 4), pix_crops(rr, rng, 4)
                lf, lr_ = [], []
                for c0 in range(0, len(cf), PIX_CHUNK):
                    qf, qr = cf[c0:c0 + PIX_CHUNK], [q.detach().requires_grad_(it < n["pix"]) for q in cr[c0:c0 + PIX_CHUNK]]
                    a_f, a_r = pix_logit(qf), pix_logit(qr)
                    lf.append(a_f.detach())
                    lr_.append(a_r.detach())
                    if it < n["pix"]:
                        r1 = torch.autograd.grad(a_r.sum(), qr, create_graph=True)
                        (len(qf) / len(cf) * (F.softplus(-a_r).mean() + F.softplus(a_f).mean()
                                              + R1_PIX / 2 * sum(g.pow(2).sum() for g in r1) / len(qr))).backward()
                if it == 0:
                    lp_f, lp_r = torch.cat(lf), torch.cat(lr_)
                    duo_acc["pix"] = 0.95 * duo_acc["pix"] + 0.05 * float(((lp_r > 0).float().mean() + (lp_f[:4] < 0).float().mean()) / 2)
            if it < n["full"] or it == 0:
                lf, lr_ = [], []
                for f_, r_ in zip(fs, rr):  # a pair at a time, its graph freed before the next: 512 px natives
                    qr = r_.detach().requires_grad_(it < n["full"])
                    a_f, a_r = full_logit([f_], rng), full_logit([qr], rng)
                    lf.append(a_f.detach())
                    lr_.append(a_r.detach())
                    if it < n["full"]:
                        r1 = torch.autograd.grad(a_r.sum(), qr, create_graph=True)[0]
                        ((F.softplus(-a_r).mean() + F.softplus(a_f).mean() + R1_PIX / 2 * r1.pow(2).sum()) / len(fs)).backward()
                if it == 0:
                    lq_f, lq_r = torch.cat(lf), torch.cat(lr_)
                    duo_acc["full"] = 0.95 * duo_acc["full"] + 0.05 * float(((lq_r > 0).float().mean() + (lq_f[:1] < 0).float().mean()) / 2)
            if it < n["sig"] or it < n["mat"] or it == 0:
                (ls_f, p_f), (ls_r, p_r) = sig_logit(fs, False), sig_logit(rr, False)
                if it == 0:
                    duo_acc["sig"] = 0.95 * duo_acc["sig"] + 0.05 * float(((ls_r > 0).float().mean() + (ls_f[:1] < 0).float().mean()) / 2)
                if it < n["sig"]:
                    terms.append(F.softplus(-ls_r).mean() + F.softplus(ls_f).mean())
                tf = torch.stack([replay_t[-1]] + [replay_t[i] for i in old])
                wrong = lambda m: torch.stack([tvec(int(i)) for i in rng.integers(N_EV, len(idx), size=m)])  # noqa: E731
                lm_f = mat_logit(p_f, tf, wrong(len(fs)))
                lm_r = mat_logit(p_r, torch.stack([tvec(int(i)) for i in ri]), wrong(len(rr)))
                if it == 0:
                    duo_acc["mat"] = 0.95 * duo_acc["mat"] + 0.05 * float(((lm_r > 0).float().mean() + (lm_f[:1] < 0).float().mean()) / 2)
                    res["mat_r"] = float((lm_r > 0).float().mean())
                if it < n["mat"]:
                    m_opt.zero_grad(set_to_none=True)
                    (F.softplus(-lm_r).mean() + F.softplus(lm_f).mean()).backward()
                    m_opt.step()
            if it < n["col"] or it == 0:
                lc_f, lc_r = col_logit(fs), col_logit(rr)
                if it == 0:
                    duo_acc["col"] = 0.95 * duo_acc["col"] + 0.05 * float(((lc_r > 0).float().mean() + (lc_f[:1] < 0).float().mean()) / 2)
                if it < n["col"]:
                    terms.append(F.softplus(-lc_r).mean() + F.softplus(lc_f).mean())
            if terms:
                sum(terms).backward()
            if terms or it < n["pix"] or it < n["full"]:
                d_opt.step()
        o = st["duo_orph"]
        for k, v in (("f", orphans(fake.detach())), ("r", float(np.mean([orphans(r[None]) for r in rr])))):
            o[k] = v if o[k] is None else 0.98 * o[k] + 0.02 * v
        res.update({f"acc_{k}": v for k, v in duo_acc.items()}, orph_f=o["f"], orph_r=o["r"])
        return res

    def g_terms(fake, raw, j, rng):
        """-> {name: (weight, surrogate)}: each critic's gradient taken on a detached leaf, so its graph is freed
        before the rollout's backward, and (fake * gx).sum() carries it (iris_caption, same reason)."""
        advs, info, real = {}, {}, real_nat(j)[None]
        for name, w, f in (("orph", W_ORPH, orphan_excess), ("near", W_NEAR, near_excess)):
            term = f(raw, fake.detach(), real) if w else None
            if term is not None:
                advs[name] = (w, term)
                info[f"res_{name}"] = float(term.detach())
        if W_TXT or W_PREF:
            with torch.no_grad():
                v_r = sig_vec(real[0], False)
            leaf = fake[0].detach().requires_grad_(True)
            v_f = sig_vec(leaf, True)
            dirs = []
            if W_TXT:
                dirs.append(("txt", W_TXT, title_vec(rs[idx[j]][2].split("\n\n")[0])))
            if W_PREF:
                dirs.append(("pref", W_PREF, pref_u))
            for name, w, d in dirs:
                c_r, c_f = float(v_r @ d), v_f @ d
                info[f"{name}_gap"] = c_r - float(c_f)
                if float(c_f) < c_r:  # the hinge: level with the real costs nothing
                    g = torch.autograd.grad(-c_f, leaf, retain_graph=True)[0]
                    advs[name] = (w, (fake[0] * g).sum())
        leaf = fake[0].detach().requires_grad_(True)
        lg, pooled = sig_logit([leaf], True)
        ks = [("sig", W_SIG, lg)]
        if W_MAT:
            ks.append(("mat", W_MAT, mat_logit(pooled, tvec(j)[None], tvec(int(rng.integers(N_EV, len(idx))))[None])))
        ks.append(("pix", W_PIX, None))
        if W_COL:
            ks.append(("col", W_COL, col_logit([leaf])))
        if W_FULL:
            ks.append(("full", W_FULL, None))
        for kk, ww, lgt in ks:
            if not ww or duo_gate(kk) == 0:
                continue
            if lgt is None:
                # the generator's pull reads as many crops as cover a quarter of the image, 4 to 16: Iris's 4 covered its
                # 64-192 px natives, and on a 512 px scene they are 6% of it, the rest unjudged at pixel scale that step
                nq = min(16, max(4, round(leaf.shape[1] * leaf.shape[2] / (4 * DUO_CROP ** 2))))
                lgt = pix_logit(pix_crops([leaf], rng, nq)) if kk == "pix" else full_logit([leaf], rng)
            term = F.softplus(-lgt).mean()
            gx = torch.autograd.grad(term, leaf, retain_graph=kk == "sig")[0]
            advs[kk] = (ww * duo_gate(kk), (fake[0] * gx).sum())
            info[f"g_{kk}"] = float(term)
        return advs, info

    def evaluate():
        """Flow MSE of the EMA, which is what best.pt stores and every draw reads (iris_caption's swap())."""
        g = torch.Generator(dev).manual_seed(0)
        res = {sg: [] for sg in EVAL_SIG}
        model.eval()
        with torch.no_grad():
            live = [p.detach().cpu() for p in params]
            for p, e in zip(params, ema):  # one tensor at a time: the fp32 EMA whole is 5.2 GB
                p.copy_(e)
            for j in range(N_EV):
                x = item(j, pd.AREA_HI)
                nz = torch.randn(x.shape, generator=g, device=dev)
                for sg in EVAL_SIG:
                    z = (1 - sg) * x + sg * nz
                    res[sg].append(float(((net(z, torch.full((1,), sg * 1000, device=dev), text([j])) - (nz - x)) ** 2).mean()))
            for p, q in zip(params, live):
                p.copy_(q)
        model.train()
        return {sg: float(np.mean(v)) for sg, v in res.items()}

    def save(e):
        st["evals"][st["step"]] = e
        mean = float(np.mean(list(e.values())))
        print(f"eval step {st['step']} {st['train_s'] / 3600:.2f} h: " + " ".join(f"s{k} {v:.4f}" for k, v in e.items())
              + f" mean {mean:.4f}", flush=True)
        better = mean < st["best"]
        st["best"] = min(mean, st["best"])
        e_sd = {k: v.to(torch.bfloat16) for k, v in zip(keys, ema)}
        e_sd.update({k: v for k, v in weights(model).items() if k not in e_sd})  # buffers
        torch.save({"model": e_sd, "raw": weights(model), "opt": opt.state_dict(), "state": st, "disc": disc.state_dict(),
                    "d_opt": d_opt.state_dict(), "mat": mat.state_dict(), "m_opt": m_opt.state_dict()}, f"{out}/last.pt.tmp")
        os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
        if better:  # flow loss: a floor on damage, not the target (the hourly bench is)
            torch.save({"model": e_sd, "state": st}, f"{out}/best.pt")

    if st["step"] == 0:
        st["evals"][0] = evaluate()
        print("eval step 0: " + " ".join(f"s{k} {v:.4f}" for k, v in st["evals"][0].items()), flush=True)
    rng = np.random.default_rng(st["step"] + 1)
    since, t_log, run, bad = st["train_s"], time.time(), {}, 0
    while st["train_s"] < TRAIN_S:
        t0 = time.time()
        j = int(rng.integers(N_EV, len(idx)))
        area = pd.AREA_LO if rng.random() < MIX else pd.AREA_HI
        pool = [i for i in buckets[(area, canvas(j, area)[1:])] if i != j]
        js = [j] + ([int(i) for i in rng.choice(pool, size=min(B - 1, len(pool)), replace=False)] if pool else [])
        # the MSE norm the adaptive weights read is a running one, so the adversarial backward can come first: the
        # MSE's 2.6 GB of gradients alive through the rollout and the critics' graphs OOMed every G step, even at 480^2
        gen = st["step"] % ADT_G == 0 and st["d_steps"] >= DWARM and "n_mse" in st
        where, info, tl = None, {}, [t0]

        def lap(k):  # per-phase seconds in the log: one sync per phase, against a ~12 s step
            torch.cuda.synchronize()
            info[f"t_{k}{'G' if gen else 'D'}"], tl[0] = time.time() - tl[0], time.time()
        try:
            fake, raw = rollout(j, area, gen, rng)
            lap("roll")
            if gen:
                advs, extra = g_terms(fake, raw, j, rng)
                info.update(extra)
                total = 0
                for name, (w, term) in advs.items():  # VQGAN's adaptive weight on the final layer
                    gn = torch.stack(torch._foreach_norm(torch.autograd.grad(term, last, retain_graph=True)))
                    # capped as Iris's ADT weight is: a term with ~0 gradient at the last layer (near, res ~0.01) got lam
                    # ~1e9 on a quarter of pd-iris's G steps, and under the global clip that one term was the whole update
                    lam = min(float(w * st["n_mse"] / (gn.norm() + 1e-12)), 1e4)
                    total = total + lam * term
                    info[f"lam_{name}"] = lam
                if advs:
                    total.backward()
                advs = total = None
                lap("adv")
            raw = None
            if gen:  # the adversarial gradients hold 2.6 GB, and B=2's MSE beside them OOMed: row j alone, as Iris's was
                torch.cuda.empty_cache()
            xs = []
            for i in js[:1] if gen else js:
                x = item(i, area)
                if rng.random() < 0.5 and not s.LR_WORDS.search(rs[idx[i]][2]):
                    x = x.flip(-1)
                xs.append(x)
            x = torch.cat(xs)
            u = torch.sigmoid(torch.randn(len(xs), device=dev))
            sg = (SHIFT * u / (1 + (SHIFT - 1) * u)).view(-1, 1, 1, 1)
            nz = torch.randn_like(x)
            v = net((1 - sg) * x + sg * nz, sg.flatten() * 1000, text([None if rng.random() < DROP else i for i in js[:len(xs)]]))
            loss = ((v - (nz - x)) ** 2).mean()
            gm = float(torch.stack(torch._foreach_norm(torch.autograd.grad(loss, last, retain_graph=True))).norm())
            st["n_mse"] = gm if "n_mse" not in st else 0.9 * st["n_mse"] + 0.1 * gm
            info["mse"] = float(loss)
            loss.backward()
            v = loss = None
            lap("mse")
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
            lap("opt")
            info.update(duo_d(fake, j, rng))
            lap("crit")
            st["d_steps"] += 1
            fake = None
        except torch.OutOfMemoryError as e:  # where, then out of the handler: its traceback's frames hold the step's tensors
            where = " < ".join(f"{f.name}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__))
                               if f.filename.endswith("pixeldit_duo.py"))
        if where:
            opt.zero_grad(set_to_none=True)
            d_opt.zero_grad(set_to_none=True)
            v = loss = fake = raw = advs = total = None
            torch.cuda.empty_cache()
            bad += 1
            assert bad < 50, f"50 OOM-skipped steps by step {st['step']}"
            print(f"step {st['step']} OOM at {area} area {canvas(j, area)} {'G' if gen else 'D'} step, {where}; skipped", flush=True)
            st["step"] += 1
            continue
        torch.cuda.empty_cache()  # the critic step's blocks back before the next rollout needs them
        if st["step"] % 4 == 0:
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach().cpu().float() for p in params], 1 - EMA ** 4)
            lap("ema")
        st["step"] += 1
        st["train_s"] += time.time() - t0
        for k, val in info.items():
            run.setdefault(k, []).append(val)
        if time.time() - t_log > 120:
            print(f"step {st['step']} {st['train_s'] / 3600:.2f} h {st['train_s'] / st['step']:.1f} s/step "
                  + " ".join(f"{k} {np.mean(vs):.4f}" for k, vs in run.items())
                  + f" peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
            torch.cuda.reset_peak_memory_stats()
            run, t_log = {}, time.time()
        if st["train_s"] - since >= EVAL_S:
            since = st["train_s"]
            save(evaluate())
    save(evaluate())


if __name__ == "__main__":
    main(sys.argv[1])

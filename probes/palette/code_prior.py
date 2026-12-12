# The coarse code's prior (todo/215; owner 2026-12-09: the code's prior sees everything the chain drew, not the plan
# alone). arp3's sequence (condition + geo, the 64 palette slots, the 256 plan cells) continued by the arch.cq A's code:
# 4 x 4 cells x 8 FSQ digits, channel-major, so the first channels (the most a bit, code_ladder) are drawn first for the
# whole window. Starts from arp3's weights; the loss is on the code only, so arp3 still draws the plan and palette and
# this net only continues them. Codes from code_cache.py; captions dropped at arp3's rate, so one net reads both ways.
# Evals: held code NLL a digit, with and without the caption, against the digits' entropy (the code is used if the prior
# beats that, the caption carries what the drop costs).
#   train: PRIOR_OUT=scratchpad/cprior1 [CODES=code_cq3 TRAIN_S=3600 BATCH=64] .venv/bin/python probes/palette/code_prior.py
#   draw:  .venv/bin/python probes/palette/code_prior.py draw PRIOR_OUT SEEDS OUT.pt [TEMP]
#          -> {draw seed: (64, 4, 4, 8) levels} for the bench, read by `eval --set a.z=file --set a.codes=OUT.pt`
import glob
import os
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]
INIT = "scratchpad/arp3"
NC, CQ, CQL = 16, 8, 5  # code cells, channels, levels (cq3's arch)
NT = NC * CQ


def codenet():
    import torch
    from torch import nn
    import scene_prior as SP
    from prior_ar import arnet

    class CodeNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.base = arnet("pal")
            D = s.base.pos.shape[1]
            s.code, s.start = nn.Embedding(CQL, D), nn.Parameter(torch.zeros(D))
            s.cpos = nn.Parameter(torch.randn(NT, D) * 0.02)
            s.ocode = nn.Linear(D, CQL)
            nn.init.zeros_(s.ocode.weight); nn.init.zeros_(s.ocode.bias)

        def forward(s, cells, pal, geo, c, keep, outside, code):
            """arp3's inputs and code (b, NT) levels -> (b, NT, CQL) logits, digit t predicted from everything before it"""
            B = s.base
            b = len(cells)
            c0 = B.null.expand(b, -1) if c is None else torch.where(keep[:, None], B.cond(c), B.null)
            x = torch.cat([(c0 + B.geo(geo))[:, None], B.pal(pal), B.cell(cells)], 1) + B.pos  # 321: the whole prefix
            z = lambda k: torch.zeros(b, k, x.shape[-1], device=x.device)  # as arp3: slot 64 + j predicts cell j
            x = x + torch.cat([z(SP.NS), B.outf(outside.long()), z(1)], 1)
            x[:, -1] = x[:, -1] + s.start
            x = torch.cat([x, s.code(code[:, :-1]) + s.cpos[1:]], 1)
            m = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
            return s.ocode(B.norm(B.enc(x, mask=m, is_causal=True))[:, -NT:])

    return CodeNet()


def flat(code):
    """(b, 4, 4, 8) levels -> (b, NT) channel-major"""
    return code.permute(0, 3, 1, 2).reshape(len(code), NT)


def unflat(t):
    return t.view(len(t), CQ, 4, 4).permute(0, 2, 3, 1)


def draw(net, cells, pal, geo, c, keep, seed=0, temp=1.0):
    """-> (b, 4, 4, 8) levels, one digit a pass (ponytail: no KV cache, 128 passes of 449 tokens; add one if it matters)"""
    import torch
    import scene_prior as SP
    g = torch.Generator(cells.device).manual_seed(seed)
    code = torch.zeros(len(cells), NT, dtype=torch.long, device=cells.device)
    with torch.no_grad():
        for t in range(NT):
            lg = net(cells, pal, geo, c, keep, cells == SP.PK, code)[:, t].float() / temp
            code[:, t] = torch.multinomial(lg.softmax(-1), 1, generator=g)[:, 0]
    return unflat(code)


def load(out, dev):
    import torch
    ck = torch.load(f"{out}/best.pt", map_location=dev, weights_only=False)
    net = codenet().to(dev).eval()
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    return net


def bench_inputs(dev):
    """the bench windows as arp3 reads them: real plan, palette ids of the slots they use, full caption, geo"""
    import torch
    import scene_prior as SP
    from pad.gen.edgecol import eval as E, nets as N
    b = E.load_bench(dev)
    bc = torch.load("scratchpad/edgecol/bench_cond.pt", map_location=dev)
    KC = torch.from_numpy(np.load(f"{INIT}/colour_k{SP.NK}.npy")).to(dev)
    m = torch.where(b["bins"].bool(), b["btk"], N.OUTT)
    used = torch.zeros(len(m), N.OUTT + 1, dtype=torch.bool, device=dev).scatter_(1, m.flatten(1), True)[:, :SP.NS]
    pal = torch.where(used, torch.cdist(b["bpv"].float(), KC[None].expand(len(m), -1, -1)).argmin(-1), SP.UNUSED)
    return b["bpl"].long(), pal, bc["geo"], bc["c"].float(), m


def draw_main(out, seeds, path, temp=1.0):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(out, dev)
    cells, pal, geo, c, _ = bench_inputs(dev)
    on, res = torch.ones(len(cells), dtype=torch.bool, device=dev), {}
    for s in seeds:
        for i in range(0, len(cells), 64):  # eval.py's chunks: draw_a's seed is i + the spec seed
            sl = slice(i, i + 64)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                res[i + s] = draw(net, cells[sl], pal[sl], geo[sl], c[sl], on[sl], seed=i + s, temp=temp).to(torch.int8).cpu()
    torch.save(res, path)
    print(f"{path}: {len(res)} chunks of codes, seeds {seeds}, temp {temp}", flush=True)


def main():
    import torch
    from torch import nn
    from torch.nn import functional as Fn
    import scene_prior as SP
    from pad.gen import harness
    dev, OUT = os.environ.get("DEV", "cuda"), os.environ["PRIOR_OUT"]
    TRAIN_S, BATCH, NEV = float(os.environ.get("TRAIN_S", "3600")), int(os.environ.get("BATCH", "64")), int(os.environ.get("NEV", "1024"))
    TAG = os.environ.get("CODES", "code_cq3")
    os.makedirs(OUT, exist_ok=True)
    import shutil
    shutil.copy(f"{INIT}/colour_k{SP.NK}.npy", OUT)
    KC = torch.from_numpy(np.load(f"{OUT}/colour_k{SP.NK}.npy"))
    S = SP.Data()
    C = []  # aligned with SP.Data's windows: same sets, same parts (those with a condition file)
    for d in SP.SETS:
        for f in sorted(glob.glob(f"{d}/part_*.npz")):
            if os.path.exists(f"{d}_cond/{os.path.basename(f)}"):
                z = np.load(f"{d}_{TAG}/{os.path.basename(f)}")
                assert (z["idx"] == np.load(f)["idx"]).all(), f
                C.append(z["code"])
    S.code = np.concatenate(C)
    assert len(S.code) == len(S.plan)
    tr, ev = np.flatnonzero(~S.held), np.flatnonzero(S.held)[:NEV]
    net = codenet().to(dev)
    ck = torch.load(f"{INIT}/best.pt", map_location=dev, weights_only=False)
    print(net.base.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")}), flush=True)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW([{"params": net.base.parameters(), "lr": 1e-4},  # arp3 nudged, the new parts at full rate
                             {"params": [p for n, p in net.named_parameters() if not n.startswith("base.")], "lr": 3e-4}],
                            betas=(0.9, 0.95), weight_decay=0.05)
    ac = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    rng = np.random.default_rng(0)
    pr = np.bincount(flat(torch.from_numpy(S.code[tr[:100000]]).long()).numpy().ravel(), minlength=CQL) / (100000 * NT)
    H0 = float(-(pr * np.log(pr)).sum())  # the digits' entropy: a prior that reads nothing
    EB = S.batch(ev, KC, dev, np.random.default_rng(5), full=True)
    ECODE = flat(torch.from_numpy(S.code[ev]).long()).to(dev)
    print(f"code prior: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, {len(tr)} train windows, "
          f"digit entropy {H0:.4f} nats", flush=True)

    def nll(n, pal, cells, geo, c, keep, code):
        lg = n(cells, pal, geo, c, keep, cells == SP.PK, code)
        return Fn.cross_entropy(lg.float().transpose(1, 2), code, reduction="none")  # (b, NT)

    def step(i):
        ix = rng.choice(tr, BATCH)
        pal, cells, geo, c, _ = S.batch(ix, KC, dev, rng)
        code = flat(torch.from_numpy(S.code[ix]).long()).to(dev)
        keep = torch.rand(BATCH, device=dev) >= SP.DROP_C
        with ac():
            l = nll(net, pal, cells, geo, c, keep, code).mean()
        opt.zero_grad(set_to_none=True)
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ema.update_parameters(net)
        return l

    def code_img(code):  # the first three channels as RGB, a 4 px cell 16 px wide
        return ((code[..., :3].float() / (CQL - 1)).cpu().numpy().repeat(16, 0).repeat(16, 1) * 255).astype(np.uint8)

    def evaluate(step, t):
        e, m = ema.module.eval(), {}
        pal, cells, geo, c, _ = EB
        sl = [slice(i, i + 128) for i in range(0, len(ev), 128)]
        with torch.no_grad(), ac():
            for name, k in (("cap", True), ("nocap", False)):
                keep = torch.full((len(ev),), k, device=dev)
                r = torch.cat([nll(e, pal[s], cells[s], geo[s], c[s], keep[s], ECODE[s]) for s in sl])
                m[f"nll_{name}"] = float(r.mean())
                m[f"nll_{name}_ch0"] = float(r[:, :NC].mean())  # the first channel, the most a bit
            dc = draw(e, cells[:harness.SHEET_ROWS], pal[:harness.SHEET_ROWS], geo[:harness.SHEET_ROWS],
                      c[:harness.SHEET_ROWS], torch.ones(harness.SHEET_ROWS, dtype=torch.bool, device=dev), seed=1)
        m["entropy"], m["gain"] = H0, H0 - m["nll_cap"]
        m["cap_gain"] = m["nll_nocap"] - m["nll_cap"]
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        real = unflat(ECODE[:harness.SHEET_ROWS])
        sheet = {"real code": [code_img(real[i]) for i in range(harness.SHEET_ROWS)],
                 "drawn code": [code_img(dc[i]) for i in range(harness.SHEET_ROWS)]}
        net.train()
        return harness.Eval(m, "nll_cap", sheet, watch=("nll_nocap",))

    recipe = {"kind": "code_ar", "init": INIT, "codes": TAG, "BATCH": BATCH, "COND": SP.COND, "DROP_C": SP.DROP_C}
    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    if sys.argv[1:2] == ["draw"]:
        draw_main(sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 1.0)
    else:
        main()

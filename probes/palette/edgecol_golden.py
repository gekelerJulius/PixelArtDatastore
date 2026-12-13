# Golden outputs of the old edge-then-colour code (mdm / links_mdm3 / links_reg / b_region / link_ladder / soft_warm_read /
# step_cal / draw_order_probe / tok) at tiny dims on the CPU, which tests/test_gen_edgecol.py holds pad/gen/edgecol to,
# bit for bit. Weights are set by name (weights(), copied in the test) so the fixture stores no net.
#   .venv/bin/python probes/palette/edgecol_golden.py tests/data/edgecol_golden.pt
import os
import sys
import zlib

TINY = {"MD": "48", "MDEPTH": "1", "PK": "16", "NL": "4", "SELF": "1", "CNT": "1", "RP": "3", "DSTEPS": "6", "LINKS": "1",
        "KEEP": "0", "SCHED": "sq", "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1"}  # as tests/conftest.py: a conv's weight grad sums in another order on more threads
os.environ.update(TINY)
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "scratchpad"]

import numpy as np  # noqa: E402
import torch  # noqa: E402


def weights(net):
    """every parameter and buffer from its name, so two nets with the same names hold the same weights"""
    with torch.no_grad():
        for n, p in net.state_dict().items():
            if p.is_floating_point():
                g = torch.Generator().manual_seed(zlib.crc32(n.encode()))
                p.copy_(torch.randn(p.shape, generator=g) * (0.3 / max(1, p[0].numel()) ** 0.5 if p.dim() > 1 else 0.1))
    return net


def windows():
    g = torch.Generator().manual_seed(5)
    m = torch.nn.functional.interpolate(torch.randint(0, 6, (2, 1, 8, 8), generator=g).float(), size=64)[:, 0].long()
    m = torch.where(torch.rand(2, 64, 64, generator=g) < 0.05, 7, m)
    m[1, 44:] = 64
    m[1, :, 50:] = 64
    pv = torch.randn(2, 64, 3, generator=g) * 0.2 + torch.tensor([0.5, 0, 0])
    pl = torch.randint(0, 16, (2, 16, 16), generator=g)
    pl[1, 11:] = 16
    return m, pv, pl


def main(out):
    import draw_order_probe as DOP
    import link_ladder as LL
    import soft_warm_read as SWR
    import step_cal as SC
    import b_region as BR
    import mdm
    import links_mdm3 as L3
    from links_reg import make_net, regfeat, labels
    import tok as T
    m, pv, pl = windows()
    res = {"m": m, "pv": pv, "pl": pl, "tiny": TINY}
    A = weights(make_net()).eval()
    v = L3.valid(m)
    res["alinks"], res["valid"], res["ncol"], res["stats"] = L3.alinks(m), v, L3.ncol(m), L3.stats(L3.alinks(m), v)
    torch.manual_seed(3)
    kn = (torch.rand(v.shape) < 0.4) & v
    res["kn"] = kn
    res["labels"] = labels(L3.alinks(m) > 0.5, m != mdm.OUTT)
    torch.manual_seed(4)
    res["regfeat"] = regfeat(L3.alinks(m), kn.float(), m != mdm.OUTT, v)
    for i, (rate, cdrop) in enumerate(((None, 0.15), (0.5, 0.0), (0.9, 1.0))):
        net = weights(make_net()).train()
        torch.manual_seed(10 + i)  # after the net: its init draws from the global stream regfeat's ids use
        g = torch.Generator().manual_seed(20 + i)
        loss = L3.loss(net, m, pl, g, rate, cdrop=cdrop)
        loss.backward()
        res[f"a_loss{i}"] = (loss.detach(), net.stem.weight.grad.clone(), net.out[3].weight.grad.clone())
    res["sched"] = {f"{nm}|{n}": DOP.schedule(n, 24, nm) for nm in ("linear", "sq", "cos", "sig", "front", "ramp", "pow:3",
                                                                     "knee:0.3:0.6") for n in (5, 700)}
    res["sched"].update({f"{nm}|{n}": SWR.schedule(n, 24, nm) for nm in ("warm:4:sq", "settle:2:sq") for n in (5, 700)})
    # A draws: (keep, sched, softx) through link_ladder.draw_kept, as soft_warm_read patches it
    DOP_sched = DOP.schedule
    for keep, sched, x in ((0.0, "sq", []), (0.0, "linear", []), (0.25, "linear", []), (0.0, "warm:3:sq", []),
                           (0.0, "settle:1:sq", []), (0.0, "sq", ["off"]), (0.0, "sq", ["stale"]),
                           (0.0, "sq", ["reset:3"]), (0.0, "sq", ["ema:0.5"]), (0.0, "sq", ["sharp:0.5"]),
                           (0.0, "sq", ["stale", "sharp:2"])):
        LL.KEEP, LL.SCHED, SWR.X = keep, sched, x
        DOP.schedule = SWR.schedule
        torch.manual_seed(7)
        res[f"draw_a|{keep}|{sched}|{'+'.join(x)}"] = SWR.draw(A, m, pl, steps=12, temp=0.9, seed=3, bias=0.2)
        DOP.schedule = DOP_sched
    LL.KEEP, LL.SCHED, SWR.X = 0.0, "sq", []
    # step_cal's apply arms
    cal = f"{os.path.dirname(out)}/edgecol_cal.npz"
    np.savez(cal, edges=np.array([0, 1, 2, 4, 8, 12]), temp=np.array([1.3, 0.8, 1.1, 0.9, 1.2]),
             bias=np.array([0.1, -0.2, 0.0, 0.3, -0.1]))
    SC.FILE, SC.CAL = cal, "apply"
    for arm in ("none", "sample", "both"):
        SC.ARM = arm
        torch.manual_seed(7)
        res[f"draw_cal|{arm}"] = SC.draw(A, m, pl, steps=12, seed=3)
    res["cal"] = {k: v for k, v in np.load(cal).items()}
    os.remove(cal)
    # region B
    B = weights(BR.Net()).train()
    torch.manual_seed(9)
    g = torch.Generator().manual_seed(30)
    lb = BR.loss(B, m, pv, pl, g)
    lb.backward()
    res["b_loss"] = (lb.detach(), B.stem.weight.grad.clone(), B.cand2[0].weight.grad.clone())
    lk = L3.alinks(m)
    lk[0, 10:20, 10:20] = 1 - lk[0, 10:20, 10:20]  # a drawn layout is not the real one
    lk = lk * v
    res["b_lk"] = lk
    B.eval()
    for border in ("rand", "size"):
        os.environ["BORDER"] = border
        res[f"draw_b|{border}"] = BR.draw(B, pv, m != mdm.OUTT, mdm.used(m), pl, steps=5, temp=0.8, seed=4, lk=lk)
    os.environ.pop("BORDER")
    donor = T.tokens((np.random.default_rng(0).random((16, 16, 3)) * 255).astype(np.uint8))[1]
    res["donor"], res["fill"] = donor, T.fill(res["draw_b|rand"][0].numpy().astype(np.uint8) % 64, donor)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res = {k: v.bool() if k.startswith("draw_a|") or k.startswith("draw_cal|") else v for k, v in res.items()}
    torch.save(res, out)
    print(f"saved {len(res)} goldens to {out}")


if __name__ == "__main__":
    main(sys.argv[1])

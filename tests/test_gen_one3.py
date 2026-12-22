"""pad.gen.one3 on random weights: the loss trains both groups; a draw paints only allowed slots or CLEAR inside the
size, PAD outside, and a palette of byte values or NONE; render gives RGBA with clear pixels transparent."""
import dataclasses

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pad.gen import one3 as O


def _batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.randint(0, 5, (b, O.C, O.C), generator=g)
    m[:, :, 100:] = O.PAD
    m[:, :8, :8] = O.CLEAR
    pal = torch.randint(0, 256, (b, O.K, 3), generator=g)
    pal[:, 5:] = O.NONE
    return m, pal, torch.rand(b, O.SIG, generator=g), torch.tensor([3.0, float("nan")]), torch.rand(b, 4, generator=g)


def _net():
    torch.manual_seed(0)
    return O.Net(O.Arch(d=32, depth=1, heads=2, w0=8, w1=16))


def test_loss_backward_both_groups():
    net, (m, pal, sig, taste, geo) = _net(), _batch()
    x, px, _, _ = O.hide(m, pal, np.random.default_rng(0), 3.0)
    assert (x[m == O.PAD] == O.PAD).all()
    lo, (pix, col) = O.loss(net, m, pal, x, px, sig, taste, geo)
    lo.backward()
    assert torch.isfinite(lo) and pix > 0 and col > 0
    assert net.rgb.weight.grad.abs().sum() > 0 and net.clear.grad.abs().sum() > 0


def test_plan_group_trains_and_draws():
    """with arch.pk the plan is a third hidden group: OUT blocks never hidden, its CE trains the plan head, and a
    draw leaves OUT outside the size and codes or CLEAR inside"""
    torch.manual_seed(0)
    pk = 7
    net = O.Net(O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk))
    m, pal, sig, taste, geo = _batch()
    plan = torch.randint(0, pk + 1, (2, O.P, O.P))
    plan[:, :, 13:] = pk + 1  # the PAD columns 100+ are OUT
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk)
    assert (qx[plan == pk + 1] == pk + 1).all() and (qx == pk + 2).any()
    lo, parts = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx)
    lo.backward()
    assert len(parts) == 3 and parts[2] > 0 and net.phead.weight.grad.abs().sum() > 0
    size = torch.tensor([[40, 30], [128, 7]])
    for spec in (O.Draw(steps=3, cfg=2.0), O.parse_draw(O.EVAL_DRAW, steps=4)):
        x, p = O.draw(net.eval(), sig, taste, geo, size, spec)
        assert (x[0, 40:] == O.PAD).all() and (x[1, :, 7:] == O.PAD).all() and (x != O.MASK).all()


def test_draw_and_render():
    net, (_, _, sig, taste, geo) = _net(), _batch()
    with torch.no_grad():  # lean the untrained net to NONE, so a draw without the slot rules breaks them
        net.rgb.bias.view(3, O.NONE + 1)[:, O.NONE] += 5
    size = torch.tensor([[40, 30], [128, 7]])
    assert O.parse_draw("steps=5,ps=2,tend=0.6", pe=2.0) == O.Draw(steps=5, ps=2.0, tend=0.6, pe=2.0)
    for spec in (O.Draw(steps=4), O.Draw(steps=3, cfg=2.0, temp=0.8), O.parse_draw(O.EVAL_DRAW, steps=4),
                 O.Draw(steps=4, ps=3.0, pclock=0.5, revise=0.05)):
        x, p = O.draw(net.eval(), sig, taste, geo, size, spec)
        assert (p <= O.NONE).all() and (p >= 0).all()
        for j, (h, w) in enumerate(size.tolist()):
            assert (x[j, :h, :w] <= O.CLEAR).all() and (x[j, h:] == O.PAD).all() and (x[j, :, w:] == O.PAD).all()
            ok = O.allowed(p)[j]
            assert ok[x[j, :h, :w].flatten()].all()
            px = x[j, :h, :w].flatten()
            assert (p[j][px[px < O.K]] < O.NONE).all()   # a slot a pixel uses has all three values
            rgb, rgba = O.render(x[j].numpy(), p[j].numpy(), h, w)
            assert rgb.shape == (h, w, 3) and ((rgba[..., 3] == 0) == (x[j, :h, :w] == O.CLEAR).numpy()).all()


def test_data_side_caption_reject_and_group_held(tmp_path):
    """v3_side's files: rows at reject_p >= 0.5 leave both splits, held2 replaces held, and a caption is a unit
    vector over the image's own segments (zero for an image with none)"""
    import zlib
    n = 4
    a = np.zeros((2, 3), np.uint8)
    blob = zlib.compress(a.tobytes())
    (tmp_path / "maps.bin").write_bytes(blob * n)
    np.save(tmp_path / "index.npy", np.array([[j * len(blob), len(blob), 2, 3] for j in range(n)]))
    np.save(tmp_path / "pals.npy", np.zeros((n, O.K, 3), np.uint8))
    np.save(tmp_path / "npal.npy", np.ones(n, np.uint8))
    np.save(tmp_path / "sig.npy", np.ones((n, O.SIG), np.float16))
    np.save(tmp_path / "taste.npy", np.zeros(n, np.float32))
    np.save(tmp_path / "place.npy", np.tile([0, 0, 2, 3], (n, 1)).astype(np.int32))
    np.save(tmp_path / "held.npy", np.zeros(n, bool))
    np.savez(tmp_path / "side.npz", row_img=np.array([0, 0, 1, 2]), rej=np.array([0.1, 0.9, 0.2], np.float32),
             held2=np.array([False, False, False, True]), taste=np.array([2.0, 3.0, 4.0], np.float32))
    vecs = np.eye(3, O.SIG, dtype=np.float16)
    np.save(tmp_path / "text_vecs.npy", vecs)
    np.savez(tmp_path / "text.npz", img=np.arange(3), seg=np.array([0, 1, 2]), part=np.array([0, 3, 3], np.int8),
             off=np.array([0, 3, 3, 3]))
    D = O.Data(str(tmp_path), "cpu")
    assert D.pool.tolist() == [0, 1] and D.held.tolist() == [3] and D.taste.tolist() == [2.0, 2.0, 3.0, 4.0]
    assert O.train_bench(D, 2).tolist() == [0, 1]  # the eval's training rows come from the pool alone
    c = D.caption(np.array([0, 2, 3]), np.random.default_rng(0))
    assert torch.allclose(c[0].norm(), torch.tensor(1.0)) and (c[0, 3:] == 0).all() and (c[1:] == 0).all()
    assert D.batch(np.array([0, 3]), np.random.default_rng(0))[0].shape == (2, O.C, O.C)
    # text2: a part's segments weighted by w, the kept parts by pw
    np.save(tmp_path / "text2_vecs.npy", vecs)
    np.savez(tmp_path / "text2.npz", img=np.arange(3), seg=np.array([0, 1, 2]), part=np.array([0, 3, 3], np.int8),
             off=np.array([0, 3, 3, 3]), w=np.array([1, 3, 1], np.float16))
    keep, O.KEEP = O.KEEP, (1.0,) * 5
    try:
        c2 = O.Data(str(tmp_path), "cpu", text="text2", pw=(2, 1, 1, 1, 1)).caption(np.array([0]), np.random.default_rng(0))
    finally:
        O.KEEP = keep
    assert torch.allclose(c2[0, :3], torch.nn.functional.normalize(torch.tensor([2, 0.75, 0.25]), dim=0), atol=1e-3)
    _crops(tmp_path, D)
    np.save(tmp_path / "plan.npy", np.arange(n * O.P * O.P, dtype=np.uint16).reshape(n, O.P, O.P))
    pl = O.Data(str(tmp_path), "cpu", plan=True).batch(np.array([3, 0, 3]), np.random.default_rng(0))[5]
    assert pl[:, 0, 0].tolist() == [3 * O.P * O.P, 0, 3 * O.P * O.P]


def test_pyramid_codes():
    """a coarse cell's code is the level centre nearest its blocks' mean centre; CLEAR where no block has a code,
    OUT where every block is OUT"""
    pk = 4
    cen = torch.eye(pk, 3)  # codes 0-2 point along x, y, z; code 3 is the zero vector, which no test block uses
    lv = [torch.eye(3)[:2], torch.eye(3)]  # 1 a side: x or y; 2 a side: x, y or z
    plan = torch.full((2, O.P, O.P), pk)  # all CLEAR
    plan[0, :8, :8] = 1                   # row 0: y in the top-left quarter, the rest CLEAR
    plan[0, 8:, 8:] = pk + 1              # and OUT in the bottom right
    plan[1] = 2                           # row 1: z everywhere
    l1, l2 = O.pyramid(plan, cen, lv, pk)
    assert l1[:, 0, 0].tolist() == [1, 0]  # row 1's z has no level-1 centre: the nearest of x, y (a tie, the first)
    assert l2[0].tolist() == [[1, 3], [3, 4]] and (l2[1] == 2).all()  # CLEAR is K_l (3), OUT K_l + 1 (4)


def test_plan_pyramid_trains_and_draws():
    """with arch.pyr the plan is a list of levels, coarsest first, drawn in two phases: phase A rows hide every pixel
    and each level and the palette by its window, phase B rows only pixels; the levels are one loss group (the parts
    log each after it), and a draw fills every level inside the size"""
    assert abs(O._hidden(0.95, (0, 0.1)) - 0.5) < 1e-9
    assert O._hidden(0.5, (0, 0.1)) == 0 and O._hidden(0.95, (0.1, 0.2)) == 1
    torch.manual_seed(0)
    pk, pyr, W, PW = 7, (3, 5), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    net = O.Net(O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk, pyr=pyr, pyr_w=W, pal_w=PW))
    m, pal, sig, taste, geo = _batch(8)
    taste = torch.full((8,), 3.0)
    fine = torch.randint(0, pk + 1, (8, O.P, O.P))
    fine[:, :, 13:] = pk + 1
    plan = [torch.randint(0, 4, (8, 1, 1)), torch.randint(0, 6, (8, 2, 2)), fine]
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5)
    xj, pj, _, _ = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5, pal_joint=1.0)
    xf, pf, qf, uf = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.0, front=1.0)
    assert all((q == k + 2).all() for q, k in zip(qf[:2], pyr)) and uf[2].all() and not uf[0].any()  # the first state
    aj = ((xj == O.MASK) | (m == O.PAD)).flatten(1).all(1)
    assert (pj[aj] == O.CMASK).all() and (pj[~aj] == O.CMASK).any()  # joint: no palette in A, part of it hidden in B
    assert len(qx) == 3 and (qx[2][fine == pk + 1] == pk + 1).all()
    a = ((x == O.MASK) | (m == O.PAD)).flatten(1).all(1)  # phase A: every pixel hidden
    assert 0 < a.sum() < 8
    assert not (px[~a] == O.CMASK).any() and all(not (q[~a] == k + 2).any() for q, k in zip(qx, [*pyr, pk]))
    lo, parts = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use)
    lw, pw = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, lvw=(3.0, 1.0, 1.0))
    l1 = torch.nan_to_num(O.loss(net, m, pal, x, px, sig, taste, geo, True, plan, qx, use)[3]).mean()
    assert torch.allclose(lw, lo + 2 * l1 / 3)  # LVW: the 1 x 1 level weighted 3, the parts as before
    assert all(torch.allclose(u, v, equal_nan=True) for u, v in zip(pw, parts))
    la, pr = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, pal_area=0.5)
    _, cl, _ = net(x, px, sig, taste, geo, qx)
    cc = F.cross_entropy(cl.permute(0, 3, 1, 2), pal, reduction="none")
    hc = (px == O.CMASK) & use[1][:, None, None]
    px_on = torch.stack([(m == k).flatten(1).sum(1) for k in range(O.K)], 1).float()  # each slot's pixels
    w = px_on[..., None] * hc
    by_px = ((cc * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1e-6)).mean()
    by_tok = ((cc * hc).sum((1, 2)) / hc.sum((1, 2)).clamp(min=1)).mean()
    assert torch.allclose(la, lo + 0.5 * (by_px - by_tok), atol=1e-5)  # PAL_AREA: half the palette term by pixel
    assert all(torch.allclose(u, v, equal_nan=True) for u, v in zip(pr, parts))  # the parts by token, as before
    assert not torch.allclose(by_px, by_tok)
    lo.backward()
    assert len(parts) == 6 and torch.isfinite(parts[2]) and all(p.isnan() or p > 0 for p in parts[3:])
    rows = O.loss(net, m, pal, x, px, sig, taste, geo, True, plan, qx, use)
    assert all(r.isnan().eq(~(q == k + 2).flatten(1).any(1)).all() for r, q, k in zip(rows[3:], qx, [*pyr, pk]))
    assert use[0].eq(~a).all() and use[2].eq(a).all() and rows[0][a].isnan().all()  # no pixel loss in phase A
    pa = O.loss(net, m, pal, x, px, sig, taste, geo, True, plan, qx)[0]
    assert pa[a].isfinite().all() and torch.allclose(pa[~a], rows[0][~a], equal_nan=True)  # B rows as before
    assert all(h.weight.grad is not None for h in net.pyrhead)
    fake = type("D", (), {"caps": None, "batch": lambda s, rows, rng, flip=True: (m, pal, sig, taste, geo, plan)})()
    hv = O.held(net.eval(), fake, np.arange(8), 0.5)
    assert all(np.isfinite(hv[f"held_front{s}_ce"]) for s in (1, 2, O.P))  # every level read at its frontier
    torch.rand(3)  # the masks are fixed whatever state torch's RNG is in, and held() leaves that state as it was
    st = torch.random.get_rng_state()
    assert O.train_ce(net.eval(), fake, np.arange(8), 0.5) == {f"train_{k[5:]}": v for k, v in hv.items()}
    assert torch.equal(st, torch.random.get_rng_state())
    size = torch.tensor([[40, 30], [128, 7]])
    for spec in (O.Draw(steps=3, cfg=2.0), O.parse_draw(O.EVAL_DRAW, steps=4), O.Draw(steps=2, atok=1), O.Draw(steps=2, asteps=2, previse=0.3),
                 O.parse_draw(O.EVAL_DRAW + ",pjoint=1", steps=4)):
        kept = []
        x, p = O.draw(net.eval(), sig[:2], taste[:2], geo[:2], size, spec, keep=kept)
        assert (x[0, 40:] == O.PAD).all() and (x != O.MASK).all() and (p != O.CMASK).all()
        assert all((q < k + 2).all() for q, k in zip(kept[0], [*pyr, pk]))  # every level drawn
    kept = []
    g = [torch.zeros(2, 1, 1, dtype=torch.long), None, None]
    O.draw(net.eval(), sig[:2], taste[:2], geo[:2], size, O.Draw(steps=2, asteps=2), keep=kept, given=g)
    assert (kept[0][0] == 0).all()  # a given level is kept as given
    a2 = (net.eval(), sig[:2], taste[:2], geo[:2], size)
    for spec in (O.Draw(steps=2, asteps=2, cfg=2.0, nplan=3), O.Draw(steps=2, asteps=2, nplan=2)):  # plan search
        kept, sc = [], torch.zeros(2)
        x, p = O.draw(*a2, spec, keep=kept, score=sc)
        assert (x[0, 40:] == O.PAD).all() and (x != O.MASK).all() and (p != O.CMASK).all() and sc.isfinite().all()
        assert all((q < k + 2).all() for q, k in zip(kept[0], [*pyr, pk]))
    kp, sc = [], torch.zeros(2)  # phase A alone: the plan and palette, no pixel, and the score the search compares
    xa, pa_ = O.draw(*a2, O.Draw(steps=2, asteps=2), keep=kp, phases="A", score=sc)
    assert (xa[0, :40, :30] == O.MASK).all() and (pa_ != O.CMASK).all() and (sc != 0).all()
    assert all((q < k + 2).all() for q, k in zip(kp[0], [*pyr, pk]))
    kb = []  # phase B alone from them: the plan and palette kept, every pixel drawn
    xb, pb = O.draw(*a2, O.Draw(steps=2, asteps=2), start=(xa, pa_), keep=kb, given=kp[0], phases="B")
    assert torch.equal(pb, pa_) and all(torch.equal(u, v) for u, v in zip(kb[0], kp[0])) and (xb != O.MASK).all()
    npass = {}
    for eb, cap, w in ((0.5, 400, 0), (50, 400, 0), (50, 400, 0.5), (1e9, 400, 0), (0.5, 3, 0)):  # entropy budget: every pixel
        st = {}  # drawn, the plan and palette kept; w the warm-up
        xe, pe_ = O.draw(*a2, O.Draw(steps=cap, asteps=2, eb=eb, ebw=w, tend=0.6), start=(xa, pa_), given=kp[0],
                         phases="B", stats=st)
        npass[eb, cap, w] = st["passes"]
        assert torch.equal(pe_, pa_) and (xe[0, 40:] == O.PAD).all() and (xe != O.MASK).all()
        # a budget past any step's entropy takes one pass, a small one several, and the cap ends it
        assert st["passes"] == 1 if eb > 1e3 else st["passes"] == 3 if cap == 3 else st["passes"] > 3
        assert st.get("forced", 0.0) < 1e-6  # the budget paced to the cap: its last pass commits only what fits
    assert 3 < npass[50, 400, 0] < npass[50, 400, 0.5] < 400  # the warm-up's halved budget takes more passes
    xg = torch.where(torch.rand(xa.shape, generator=torch.Generator().manual_seed(0)) < 0.3, xb, xa)  # some given
    hold = (xg != O.MASK) & (xg != O.PAD)
    for spec in (O.Draw(steps=8, asteps=2, remask=4.0), O.Draw(steps=50, asteps=2, eb=50, remask=4.0, tend=0.6)):
        st = {}  # remasking: committed pixels hidden again and redrawn, every pixel still drawn, the given ones kept
        xr, _ = O.draw(*a2, spec, start=(xg, pa_), given=kp[0], phases="B", stats=st)
        assert st["remasked"] > 0 and (xr != O.MASK).all() and (xr[0, 40:] == O.PAD).all()
        assert torch.equal(xr[hold], xg[hold])
    with pytest.raises(ValueError):
        O.draw(*a2, O.Draw(steps=4, asteps=2, eb=0.5, pjoint=1))
    s0 = torch.zeros(2)  # no text: the two passes agree, so the caption explains nothing
    O.draw(net.eval(), sig[:2] * 0, taste[:2], geo[:2], size, O.Draw(steps=2, asteps=2), phases="A", score=s0)
    assert (s0 == 0).all()
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5)
    lo, parts = O.loss(net.train(), m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use)
    ix = use[2].nonzero()[:, 0]
    for mg, more in ((0.0, False), (100.0, True)):  # a margin no gap reaches adds the term; 0 adds none (gap > 0)
        neg = (ix, -sig[ix], [("plan", 1.0, mg, None), ("pal", 1.0, mg, None)])
        ln, pn = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, neg=neg)
        assert len(pn) == len(parts) + 2 and pn[-1].isfinite() and pn[-2].isfinite() and (ln > lo + 1) == more
    ln.backward()


def test_soft_self_conditioning():
    """arch.soft: the soft inputs start at zero (a fork reads as its parent), the maps are zero on known tokens, the
    trained pass learns through them, and a draw carries them"""
    torch.manual_seed(0)
    pk, pyr, W, PW = 7, (3, 5), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    net = O.Net(O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk, pyr=pyr, pyr_w=W, pal_w=PW, soft=True))
    m, pal, sig, taste, geo = _batch(8)
    taste = torch.full((8,), 3.0)
    fine = torch.randint(0, pk + 1, (8, O.P, O.P))
    plan = [torch.randint(0, 4, (8, 1, 1)), torch.randint(0, 6, (8, 2, 2)), fine]
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5)
    out = net(x, px, sig, taste, geo, qx)
    sc = O.soft(*out, x, px, qx, O.allowed(pal))
    assert (sc[0][x != O.MASK] == 0).all() and (sc[1][px != O.CMASK] == 0).all()
    assert torch.allclose(sc[0].sum(-1)[x == O.MASK], torch.ones(())) and len(sc[2]) == 3
    ok, flat = O.allowed(pal), O.soft(*out, x, px, qx, O.allowed(pal), 1.0)  # cmix 1: uniform over each map's options
    assert torch.allclose(flat[0][x == O.MASK], (ok.float() / ok.sum(-1, keepdim=True))[:, None, None].expand_as(
        flat[0])[x == O.MASK]) and torch.allclose(flat[1][px == O.CMASK], torch.full((), 1 / (O.NONE + 1)))
    again = net(x, px, sig, taste, geo, qx, sc)
    assert all(torch.allclose(a, b) for a, b in zip([out[0], out[1], *out[2]], [again[0], again[1], *again[2]]))
    lo, _ = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, sc=sc)
    lo.backward()
    assert net.spx.weight.grad.abs().sum() > 0 and all(f.weight.grad.abs().sum() > 0 for f in net.spc)
    kept = []
    size = torch.tensor([[40, 30], [128, 7]])
    x, p = O.draw(net.eval(), sig[:2], taste[:2], geo[:2], size, O.parse_draw(O.EVAL_DRAW + ",cmix=0.5,cpal=0,ctemp=1.5,fresh=1,asteps=2", steps=4), keep=kept)
    assert (x != O.MASK).all() and (p != O.CMASK).all()


def _crops(tmp_path, D):
    """Data.crops(): a window row's vector is the tower's on its own pixels (once, then from crop_sig.npy), its caption
    its own tags; a whole row keeps its stored vector and its caption"""
    import types

    from pad import nouns
    from pad.gen import siglip
    calls = []

    class Tower:
        def __init__(s, dev):
            s.m = lambda pixel_values: calls.append(len(pixel_values)) or types.SimpleNamespace(
                pooler_output=torch.eye(O.SIG)[5].expand(len(pixel_values), -1) * 3)
        prep = staticmethod(lambda x: torch.zeros(1, 3, 4, 4))

    W = np.zeros((O.SIG, 3), np.float32)
    W[5, 1] = 10.0  # axis 5 says noun 1 ("tree") and nothing else
    head = {"W": W, "b": np.full(3, -2.0, np.float32), "vocab": np.array(["image", "tree", "cat"])}
    np.save(tmp_path / "kind.npy", np.array([0, 1, 1, 0], np.uint8))
    np.save(tmp_path / "noun_vecs.npy", np.eye(3, O.SIG, 7, dtype=np.float16))
    orig = siglip.Sig, nouns.head
    siglip.Sig, nouns.head = Tower, lambda: head
    try:
        D.crops()
        sig = D.crop_vecs(np.array([0, 1, 1]))
        assert calls == [1] and sig[1, 5] == 1 and sig[1, 0] == 0 and sig[0, 0] == 1 and D.cdone[1] and D.nc == 1  # once, then cached
        D.crop_vecs(np.array([1]))
        assert calls == [1]
        c = D.caption(np.array([0, 1]), np.random.default_rng(0))
        assert c[1, 8] == 1 and c[1].abs().sum() == 1  # the window: its one tag's vector ("tree": axis 7 + 1)
        assert torch.allclose(c[0].norm(), torch.tensor(1.0)) and c[0, 8] == 0  # the whole image: its own segments
        assert torch.allclose(D.batch(np.array([1]), np.random.default_rng(0))[2][0], torch.from_numpy(sig[1]))
    finally:
        siglip.Sig, nouns.head = orig
        D.csig = None


def test_recipes_load():
    """every one3 recipe names every Train key: a knob added without them stops a queued run at its first line"""
    import glob

    from pad.gen import config
    for f in sorted(glob.glob("pad/gen/recipes/one3*.toml")):
        config.load(f, O.Train)


def test_sparse_rows_texp_and_detail_branch():
    """sparse rows are phase B on a near-empty canvas with the plan whole; texp leans t to empty and tmix gives a share
    back to the whole range, both from the same draw as before (the off knobs leave the stream as it was); the detail
    branch starts at zero, so a grown net reads as its parent, and its output layer gets a gradient"""
    pk, pyr, W, PW = 7, (3, 5), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    m, pal, sig, _, geo = _batch(8)
    taste = torch.full((8,), 3.0)
    fine = torch.randint(0, pk + 1, (8, O.P, O.P))
    plan = [torch.randint(0, 4, (8, 1, 1)), torch.randint(0, 6, (8, 2, 2)), fine]
    hid = lambda x: ((x == O.MASK).flatten(1).sum(1) / (m != O.PAD).flatten(1).sum(1)).float()
    args = (m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5)
    torch.manual_seed(1)
    a = O.hide(*args)
    for kw in ({"sparse": 0.0}, {"texp": 0.0, "tmix": 0.3}):
        torch.manual_seed(1)
        b = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5, **kw)
        assert (a[0] == b[0]).all() and (a[1] == b[1]).all()  # off: the stream as before
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5,
                            sparse=1.0, sparse_t=0.95)
    assert (hid(x) > 0.9).all() and use[0].all() and not use[2].any()  # phase B, nearly empty
    assert all(not (q == k + 2).any() for q, k in zip(qx, [*pyr, pk])) and not (px == O.CMASK).any()
    big = torch.randint(0, 5, (512, O.C, O.C))
    bp = torch.randint(0, 256, (512, O.K, 3))
    hb = lambda **kw: ((O.hide(big, bp, np.random.default_rng(3), 3.0, **kw)[0] == O.MASK).flatten(1).float()
                       .mean(1))
    h = hb(texp=46.0)
    assert 0.85 < (h >= 0.95).float().mean() < 0.95 and (h < 0.85).float().mean() < 0.01
    h = hb(texp=15.0, tmix=0.1)
    assert 0.63 < (h >= 0.9).float().mean() < 0.79 and 0.08 < (h < 0.8).float().mean() < 0.17
    torch.manual_seed(0)
    arch = O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk, pyr=pyr, pyr_w=W, pal_w=PW)
    base = O.Net(arch)
    grown = O.Net(dataclasses.replace(arch, detail=(1, 2), detail_w=16))
    missing = grown.load_state_dict(base.state_dict(), strict=False).missing_keys
    assert missing and all(k.split(".")[0] in ("din", "rdx", "dout") for k in missing)
    base.eval(), grown.eval()
    with torch.no_grad():
        assert torch.allclose(base(x, px, sig, taste, geo, qx)[0], grown(x, px, sig, taste, geo, qx)[0])
    grown.train()
    grown.grad_ckpt = True
    lo, _ = O.loss(grown, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use)
    lo.backward()
    assert grown.dout.weight.grad.abs().sum() > 0


def test_fit_batch_picks_the_fastest_config_that_fits():
    # a fake card: memory linear in the micro-batch, halved by checkpointing at +30% time; bigger is faster a row
    def trial(mb, ck):
        mem = mb * (1 if ck else 2)
        return None if mem > 1000 else (mem, (1.3 if ck else 1.0) / mb ** 0.5)

    assert O.fit_batch(64, trial, 200) == (64, False)  # all fits: the whole batch, plain
    assert O.fit_batch(64, trial, 70) == (64, True)  # 64 checkpointed (0.163 s a row) beats 32 plain (0.177)
    assert O.fit_batch(64, trial, 40) == (32, True)  # 32 checkpointed (0.230) beats 16 plain (0.250)
    assert O.fit_batch(64, lambda mb, ck: None, 1e9) is None
    # growth: the largest plain micro-batch above 64 that fits, in steps of 32 up to 4 x
    assert O.fit_batch(64, trial, 1e9, grow=4) == (256, False)
    assert O.fit_batch(64, trial, 400, grow=4) == (192, False)  # 256 plain is 512
    assert O.fit_batch(64, trial, 200, grow=4) == (96, False)
    assert O.fit_batch(64, trial, 70, grow=4) == (64, True)  # nothing above 64 fits: as without growth


def test_grow_adds_the_detail_branch_and_keeps_the_moments(tmp_path):
    """probes/palette/one3_grow: pyr11's checkpoint under pyr12's recipe keeps every tensor and moment by name"""
    import dataclasses as dc
    import importlib.util

    from pad.gen import config
    spec = importlib.util.spec_from_file_location("one3_grow", "probes/palette/one3_grow.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    small = dict(d=32, depth=1, heads=2, w0=8, w1=16)
    r11 = config.load("pad/gen/recipes/one3_pyr11.toml", O.Train)
    r11 = dc.replace(r11, arch=dc.replace(r11.arch, **small))
    r12 = config.load("pad/gen/recipes/one3_pyr12.toml", O.Train)
    r12 = dc.replace(r12, arch=dc.replace(r12.arch, **small, detail_w=16))
    torch.manual_seed(0)
    net = O.Net(r11.arch)
    heads = {id(p) for p in net.pyrhead.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in heads]},
                             {"params": [p for p in net.parameters() if id(p) in heads], "mult": 5.0}])
    sum(p.sum() for p in net.parameters()).backward()
    opt.step()
    ema = torch.optim.swa_utils.AveragedModel(net)
    ck = {"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict()}
    ck, added, n = G.grow(ck, r11, r12)
    assert added and n > 0 and all(a.split(".")[0] in ("din", "rdx", "dout") for a in added)
    new = O.Net(r12.arch)
    new.load_state_dict(ck["net"])
    heads = {id(p) for p in new.pyrhead.parameters()}
    o2 = torch.optim.AdamW([{"params": [p for p in new.parameters() if id(p) not in heads]},
                            {"params": [p for p in new.parameters() if id(p) in heads], "mult": 5.0}])
    o2.load_state_dict(ck["opt"])
    ix = {n: i for i, (n, _) in enumerate(new.named_parameters())}
    assert torch.equal(o2.state[new.pyrhead[0].weight]["exp_avg"], opt.state[net.pyrhead[0].weight]["exp_avg"])
    assert new.dout.weight not in o2.state and len(ix) > len(list(net.parameters()))


def test_taste_tilt_scores_each_rows_own_vector(tmp_path):
    """Data.tilt: a whole row is scored on its stored vector, an encoded window on its own crop_sig vector (not the
    source's), an unencoded window not at all, and the set is cached beside the data"""
    import pickle

    from sklearn.linear_model import LinearRegression
    D = object.__new__(O.Data)
    D.sig, D.csig = np.zeros((6, O.SIG), np.float16), np.zeros((6, O.SIG), np.float16)
    D.sig[:, 0] = [5, 1, 5, 5, 5, 5]  # a window's stored vector is its source's
    D.csig[:, 0] = [0, 0, 1, 5, 5, 0]
    D.root, D.pool, D.win = str(tmp_path), np.arange(5), np.array([0, 0, 1, 1, 1, 1], bool)
    D.cdone = np.isin(np.arange(6), [4, 2])  # windows 4 and 2 encoded, 3 not
    head = LinearRegression()
    head.coef_, head.intercept_ = np.eye(O.SIG + 1)[1], 0.0  # the score is the vector's axis 0 (after one text column)
    with open(tmp_path / "head.pkl", "wb") as f:
        pickle.dump((head, np.zeros((1, O.SIG), np.float32)), f)
    hi = D.tilt(3.5, str(tmp_path / "head.pkl"))
    assert sorted(hi.tolist()) == [0, 4]
    assert D.tilt(3.5, "no-such-head.pkl").tolist() == hi.tolist()  # read from the cache


def test_contrast_front_reads_only_the_first_state():
    """first_state: the rows with every plan code hidden on every level (OUT, never hidden, counts as hidden): all the
    front rows, no phase B row, and a phase A row only before its clock commits a code"""
    pk, pyr, W, PW = 7, (3, 5), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    m, pal, *_ = _batch(64)
    fine = torch.randint(0, pk + 1, (64, O.P, O.P))
    fine[:, :, 13:] = pk + 1
    plan = [torch.randint(0, 4, (64, 1, 1)), torch.randint(0, 6, (64, 2, 2)), fine]
    hid = lambda **k: O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, **k)
    ks = [*pyr, pk]
    assert O.first_state(hid(front=1.0)[2], ks).all()
    assert not O.first_state(hid(phase_a=0.0)[2], ks).any()
    _, _, qx, use = hid(phase_a=0.5, front=0.25)
    f = O.first_state(qx, ks)
    assert 0 < f.sum() < use[2].sum() and not (f & ~use[2]).any()
    assert all(((q[f] == k + 2) | (q[f] == k + 1)).all() for q, k in zip(qx, ks))
    given = torch.stack([(q < k + 1).flatten(1).any(1) for q, k in zip(qx, ks)]).any(0)  # a code committed
    assert given[use[2] & ~f].all()


def test_contrast_terms_each_read_their_own_rows():
    """NEG's terms: the palette's gap is its training CE's (pal_area's mix) under the other caption minus under its own;
    KEEP limits a term to its rows, and a term with no row adds nothing; the plan's term is as before"""
    torch.manual_seed(0)
    pk, pyr, W, PW = 7, (3, 5), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    net = O.Net(O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk, pyr=pyr, pyr_w=W, pal_w=PW))
    m, pal, sig, _, geo = _batch(8)
    taste = torch.full((8,), 3.0)
    plan = [torch.randint(0, 4, (8, 1, 1)), torch.randint(0, 6, (8, 2, 2)), torch.randint(0, pk + 1, (8, O.P, O.P))]
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, front=1.0)
    assert (px == O.CMASK).all() and O.first_state(qx, [*pyr, pk]).all()
    ix, sn = torch.arange(8), sig.roll(1, 0)
    own = O.loss(net, m, pal, x, px, sig, taste, geo, True, plan, qx, use)
    oth = O.loss(net, m, pal, x, px, sn, taste, geo, True, plan, qx, use)
    lo, parts = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, pal_area=0.0)
    keep = torch.arange(8) < 3
    for pa in (0.0, 0.5):
        neg = (ix, sn, [("plan", 1.0, 0.0, None), ("pal", 1.0, 0.0, keep)])
        _, pn = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, neg=neg, pal_area=pa)
        assert torch.allclose(pn[-2], (oth[2] - own[2]).nanmean(), atol=1e-5)
        if not pa:  # by token alone the palette's gap is the parts' palette CE apart, on KEEP's rows
            assert torch.allclose(pn[-1], (oth[1] - own[1])[keep].mean(), atol=1e-5)
    big = 100.0  # a margin no gap reaches: each term adds weight * (margin - gap) on its rows, a row's batch share
    lp, _ = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, neg=(ix, sn, [("pal", 1.0, big, keep)]))
    want = (big - (oth[1] - own[1])[keep]).sum() / 8
    assert torch.allclose(lp - lo, want, atol=1e-4)
    none = torch.zeros(8, dtype=torch.bool)
    l0, p0 = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, neg=(ix, sn, [("pal", 1.0, big, none)]))
    assert torch.allclose(l0, lo) and p0[-1].isnan()
    lp.backward()
    assert net.pyrhead[0].weight.grad is not None


def test_lvw_weighs_the_plan_levels():
    """LVW weighs each level of the training loss: pix + pal + the mean over levels of w * CE"""
    torch.manual_seed(0)
    pk, pyr, W, PW = 7, (3, 5), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    net = O.Net(O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk, pyr=pyr, pyr_w=W, pal_w=PW))
    m, pal, sig, _, geo = _batch(8)
    taste = torch.full((8,), 3.0)
    plan = [torch.randint(0, 4, (8, 1, 1)), torch.randint(0, 6, (8, 2, 2)), torch.randint(0, pk + 1, (8, O.P, O.P))]
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5)
    lvw = [3.0, 1.0, 2.0]  # LVW weighs each level as before: pix + pal + mean over levels of w * CE
    lw, parts = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, lvw=lvw)
    rows = O.loss(net, m, pal, x, px, sig, taste, geo, True, plan, qx, use)
    z = lambda r: torch.nan_to_num(r).mean()
    assert torch.allclose(lw, z(rows[0]) + z(rows[1]) + sum(w * z(r) for w, r in zip(lvw, rows[3:])) / 3, atol=1e-5)


def test_negatives_pick_each_terms_first_state_rows():
    """negatives(): no term, no NEG; with contrast_front each term's KEEP is its group's first state among the rows
    picked (phase A caption rows at some term's first state), and the loss takes it end to end"""
    pk, pyr, W, PW = 7, (3, 5), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    a = O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk, pyr=pyr, pyr_w=W, pal_w=PW)
    torch.manual_seed(0)
    net = O.Net(a)
    m, pal, sig, _, geo = _batch(64)
    taste = torch.full((64,), 3.0)
    plan = [torch.randint(0, 4, (64, 1, 1)), torch.randint(0, 6, (64, 2, 2)), torch.randint(0, pk + 1, (64, O.P, O.P))]
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.6, front=0.2)
    capr = torch.arange(64) % 5 != 0
    R = lambda **k: type("R", (), {"arch": a, "contrast": 0.0, "contrast_m": 0.0, "contrast_pal": 0.0,
                                   "contrast_pal_m": 0.0, "contrast_front": 0.0, **k})()
    assert O.negatives(R(), capr, use, qx, px, sig) is None
    ix, sn, terms = O.negatives(R(contrast=1.0, contrast_m=1.5, contrast_pal=0.5, contrast_pal_m=0.5,
                                  contrast_front=1.0), capr, use, qx, px, sig)
    fp, fc = O.first_state(qx, [*pyr, pk]), (px == O.CMASK).flatten(1).all(1)
    assert torch.equal(ix, (capr & use[2] & (fp | fc)).nonzero()[:, 0]) and torch.equal(sn, sig[ix].roll(1, 0))
    assert [t[:3] for t in terms] == [("plan", 1.0, 1.5), ("pal", 0.5, 0.5)]
    assert torch.equal(terms[0][3], fp[ix]) and torch.equal(terms[1][3], fc[ix]) and (fc & ~fp)[ix].any()
    ix2, _, t2 = O.negatives(R(contrast_pal=1.0), capr, use, qx, px, sig)  # not front: every phase A caption row
    assert torch.equal(ix2, (capr & use[2]).nonzero()[:, 0]) and [t[0] for t in t2] == ["pal"] and t2[0][3] is None
    lo, parts = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use, neg=(ix, sn, terms),
                       pal_area=0.5)
    assert parts[-1].isfinite() and parts[-2].isfinite()
    lo.backward()


def test_pca_tree_splits_the_widest_direction_first():
    """pca_tree: a permutation; two far clusters part at the first digit, and within each the next widest axis"""
    g = torch.Generator().manual_seed(0)
    c = torch.randn(8, 3, generator=g) * 0.01
    c[:4, 0] += 10  # the widest direction: codes 0-3 against 4-7
    c[[0, 1, 4, 5], 1] += 1  # then axis 1 within each
    leaf = O.pca_tree(c)
    assert sorted(leaf.tolist()) == list(range(8))
    side = leaf // 4
    assert len(set(side[:4].tolist())) == 1 and len(set(side[4:].tolist())) == 1 and side[0] != side[4]
    assert (leaf[0] // 2 == leaf[1] // 2) and (leaf[4] // 2 == leaf[5] // 2) and (leaf[0] // 2 != leaf[2] // 2)
    with pytest.raises(AssertionError):
        O.pca_tree(torch.randn(6, 3))


def test_tree_head_is_a_normalised_path_product():
    """TreeHead's outputs are log-probabilities over the codes and CLEAR (they sum to 1), each code's the product of
    its path's node sigmoids, in the code order its leaf buffer gives"""
    torch.manual_seed(0)
    h = O.TreeHead(5, 8)
    h.leaf.copy_(torch.tensor([3, 0, 7, 1, 2, 6, 4, 5]))
    x = torch.randn(4, 5)
    lp = h(x)
    assert lp.shape == (4, 9) and torch.allclose(lp.logsumexp(-1), torch.zeros(4), atol=1e-5)
    v, c = h.node(x), h.clear(x)[:, 0]
    for code in range(8):
        b, n, want = h.leaf[code].item(), 0, F.logsigmoid(-c)
        for j in reversed(range(3)):
            d = (b >> j) & 1
            want = want + F.logsigmoid(v[:, n] if d == 0 else -v[:, n])
            n = 2 * n + 1 + d
        assert torch.allclose(lp[:, code], want, atol=1e-5)
    assert torch.allclose(lp[:, 8], F.logsigmoid(c), atol=1e-6)


def test_tree_net_trains_draws_and_keeps_its_trees():
    """arch.tree: every plan level's head a TreeHead; the loss trains its nodes, a draw fills every level, and the
    trees set from the centres are saved with the net"""
    torch.manual_seed(0)
    pk, pyr, W, PW = 8, (2, 4), ((0, 0.3), (0.3, 0.6), (0.6, 1.0)), (0.3, 1.0)
    net = O.Net(O.Arch(d=32, depth=1, heads=2, w0=8, w1=16, pk=pk, pyr=pyr, pyr_w=W, pal_w=PW, tree=True))
    assert all(isinstance(h, O.TreeHead) for _, h, _ in net.levels())
    cens = [F.normalize(torch.randn(k, 6), dim=-1) for k in (*pyr, pk)]
    net.set_tree(cens)
    assert all(torch.equal(h.leaf, O.pca_tree(c)) for (_, h, _), c in zip(net.levels(), cens))
    assert torch.equal(net.state_dict()["phead.leaf"], O.pca_tree(cens[2]))
    m, pal, sig, _, geo = _batch(8)
    taste = torch.full((8,), 3.0)
    plan = [torch.randint(0, 3, (8, 1, 1)), torch.randint(0, 5, (8, 2, 2)), torch.randint(0, pk + 1, (8, O.P, O.P))]
    x, px, qx, use = O.hide(m, pal, np.random.default_rng(0), 3.0, 3.0, plan, 2.0, pk, pyr, W, PW, 0.5, front=0.3)
    lo, parts = O.loss(net, m, pal, x, px, sig, taste, geo, plan=plan, planx=qx, use=use)
    lo.backward()
    assert torch.isfinite(lo) and all(h.node.weight.grad.abs().sum() > 0 for _, h, _ in net.levels())
    size = torch.tensor([[40, 30]] * 8)
    xd, _ = O.draw(net.eval(), sig, taste, geo, size, O.parse_draw(O.EVAL_DRAW, steps=4))
    assert (xd != O.MASK).all()

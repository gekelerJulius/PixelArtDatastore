# The scene-prior read (docs .../8-any-vs-raster/18-the-plan-read-and-the-scene-prior.md): A+B on the bench as
# queue_planread.sh runs them, but each window's palette, colour count and plan are drawn together by the scene prior,
# conditioned on the bench scene's full caption (L2.bench's pooled SigLIP2 text, pooled as the prior's cache pools it)
# and its geo. The bench scenes are not in s64b, so none was seen in training. Env as queue_planread.sh, plus
# SCENE (the prior's checkpoint dir), SCENE_C cap|shuf|null (shuf rolls captions one window on), SCENE_T.
import os
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LINKS", "1")
import link_ladder as LL  # noqa: E402
import links_mdm3 as L3  # noqa: E402
import links_diag as D  # noqa: E402
import mdm  # noqa: E402
import plan_prior  # noqa: E402
import scene_prior as SP  # noqa: E402

SCENE, SCENE_C, SCENE_T = os.environ["SCENE"], os.environ.get("SCENE_C", "cap"), float(os.environ.get("SCENE_T", "1.0"))
SEED = int(os.environ.get("SEED", "0"))
SCENE_STEPS = int(os.environ.get("SCENE_STEPS", "32"))  # A's step sweep (64 -> 1024: DINO 31.7 -> 14.9) asks the same of the prior
ST = {}
_used = mdm.used
# COLOUR=cell (2026-11-21, deploy_gap_read.py): painting the codebook centroids puts every drawn colour on the 1024 codes
# (AUC 0.996 on the distance to the nearest code) and gives two slots of one code one colour (39% of real palettes have
# such a pair). cell: each used slot takes a random real palette colour (s64b) from its code's k-means cell instead.
COLOUR = os.environ.get("COLOUR", "code")


def cell_colours(pal, KC, u, lab, n=20000):
    """ponytail: the cell's real colours drawn uniformly, blind to the slot and its palette; a learned exact-colour head
    on the prior is the full fix"""
    P = np.load(SP.PALS, mmap_mode="r")
    rows = np.sort(np.random.default_rng(0).choice(len(P), n, replace=False))
    p = torch.from_numpy(np.asarray(P[rows]).astype(np.float32)).to(KC.device)
    col = p[..., 1:][p[..., 0] > 0.5]
    code = torch.cat([torch.cdist(c, KC).argmin(1) for c in col.split(50000)])
    order = code.argsort()
    col, start = col[order], torch.searchsorted(code[order], torch.arange(len(KC) + 1, device=KC.device))
    cnt = start[1:] - start[:-1]
    g = torch.Generator(KC.device).manual_seed(SEED)
    c = pal.clamp(max=SP.NK - 1)
    pick = start[c] + (torch.rand(c.shape, generator=g, device=KC.device) * cnt[c]).long().clamp(max=cnt[c] - 1).clamp(min=0)
    out = torch.where((cnt[c] > 0)[..., None], col[pick.clamp(max=len(col) - 1)], lab)
    print(f"COLOUR cell: {len(col)} real colours, {int((cnt == 0).sum())} empty codes", flush=True)
    return out * u[..., None]


def bench(dev):
    """L2.bench with pv and own replaced by the drawn palettes; the drawn plans and counts kept for the hooks below"""
    b, tx = _bench(dev)  # noqa: F821 (set in __main__)
    dev = torch.device(dev)  # links_mdm6 passes the name
    net = SP.SceneNet().to(dev).eval()
    net.load_state_dict({k[7:]: v for k, v in torch.load(f"{SCENE}/best.pt", map_location=dev)["ema"].items() if k.startswith("module.")})
    KC = torch.from_numpy(np.load(f"{SCENE}/colour_k{SP.NK}.npy")).to(dev)
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
    cells = torch.where(torch.nn.functional.avg_pool2d(bins[:, None].float(), mdm.G // 16)[:, 0] > 0.5, 0, SP.PK).flatten(1)
    c = b["pooled"].float()
    c = c.roll(1, 0) if SCENE_C == "shuf" else c
    keep = torch.full((len(c),), SCENE_C != "null", device=dev)
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        pal, pl = SP.draw(net, cells, b["geo"][:, :4].float(), c, keep, temp=SCENE_T, seed=SEED, steps=SCENE_STEPS)
    u = pal != SP.UNUSED
    u[:, 0] |= ~u.any(1)  # ponytail: a window drawn with no colour gets slot 0; count it if it ever shows
    lab = KC[pal.clamp(max=SP.NK - 1)] * u[..., None]
    if COLOUR == "cell":
        lab = cell_colours(pal, KC, u, lab)
    if COLOUR == "head":  # scene_colour.py's exact colours, drawn given the codes, the plan and the caption
        import scene_colour
        lab = scene_colour.deploy(pal, pl, b["geo"][:, :4].float(), c, keep, u, seed=SEED)
    b["pv"] = torch.cat([u[..., None].float(), lab], -1)
    b["own"] = [{t: lab[j, t].cpu().numpy() for t in u[j].nonzero()[:, 0].tolist()} for j in range(len(u))]
    ST.update(cells=pl, used=u, cnt=u.sum(1).clamp(1, 64))
    print(f"scene prior {SCENE} ({SCENE_C}, T {SCENE_T}, {SCENE_STEPS} steps): drawn colours {float(ST['cnt'].float().mean()):.1f} a window, "
          f"distinct plan codes {float(np.mean([len(set(p[p != SP.PK].tolist())) for p in pl.cpu().numpy()])):.1f}", flush=True)
    del net
    return b, tx


class ScenePlans(plan_prior.Fixed):
    def forward(s, cells, c):
        if s.plans is None:
            s.plans = ST["cells"]
            assert ((cells.view(len(s.plans), -1) == SP.PK) == (s.plans == SP.PK)).all(), "outside cells differ"
        return super().forward(cells, c)


def used(m):
    """the drawn used slots for the bench (links_mdm6's ball = used(btk), its one call at bench size), else mdm.used"""
    return ST.pop("used") if "used" in ST and len(m) == len(ST["used"]) else _used(m)


def draw_scene(net, ins_m, pl, steps=L3.STEPS, temp=1.0, seed=0, bias=0.0):
    """link_ladder.draw_kept with A's colour count read off the drawn palette (links_mdm6 calls it per 64 at seed i + SEED)"""
    i, ncol = seed - SEED, L3.ncol
    L3.ncol = lambda m: ST["cnt"][i:i + len(m)]
    try:
        return LL.draw_kept(net, ins_m, pl, steps, temp, seed, bias)
    finally:
        L3.ncol = ncol


if __name__ == "__main__":
    assert LL.KEEP == 0, "the real links are not this read's to give"
    # l2_ar and what it imports (l4_ar, g10e_flow) resolve as links_mdm6 resolves them in a link_ladder run: scratchpad's
    # copies, not probes/palette's (another bench grid, another canvas). So the path links_mdm6 sets, then the import.
    sys.path[:0] = [".", "scratchpad", "probes/palette"]
    import l2_ar as L2
    _bench = L2.bench
    L2.bench, mdm.used, plan_prior.PlanNet = bench, used, ScenePlans
    D.draw_c, L3.draw = LL.draw_reg, draw_scene
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")

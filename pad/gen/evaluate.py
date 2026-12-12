"""Every eval the generator's runs share, so a number means the same thing in every log that prints it:

* flow models (a LoRA trained on the flow loss, the DMD real score among them): `evaluate`, the held-out score a
  checkpoint is kept on, and `pull`, whether the denoiser moves a generated image towards its real;
* directions in image space: `bands`, the split by scale that todo/190's alignment probes read;
* drawn images: `pixel_stats` and `Reference.gap` (the named pixel statistics against the reals'), `variety`,
  `prompt`, `finish_shift`;
* palettes: `matched`, `palette_stats`, `out_of_gamut`.

Everything takes native-grid images and is cheap enough to run inside a training run's eval."""
import numpy as np

from pad.gen import iris
from pad.gen.colour import SOFT, from_oklab, oklab

EVAL_T = (0.1, 0.3, 0.5, 0.8)
GAP_T = 0.3

# --- directions: what a vector in image space holds at each scale ---------------------------------------------------

SCALES = (2, 4, 8, 16, 32)  # band k holds detail between SCALES[k-1] and SCALES[k] px; the last band is all coarser
BAND_NAMES = [f"<{SCALES[0]}"] + [f"{a}-{b}" for a, b in zip(SCALES, SCALES[1:])] + [f">{SCALES[-1]}"]


def lp(d, k):
    """(c, h, w) -> its k x k box low-pass, at full size"""
    import torch.nn.functional as F
    return F.interpolate(F.avg_pool2d(d[None], k, ceil_mode=True), size=d.shape[1:], mode="nearest")[0]


def bands(d):
    """(c, h, w) -> len(SCALES) + 1 tensors that sum to d, finest first"""
    ls = [d] + [lp(d, k) for k in SCALES]
    return [a - b for a, b in zip(ls, ls[1:])] + [ls[-1]]


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


# --- flow models -----------------------------------------------------------------------------------------------------

def edge_share(nat, win=8):
    """(1, 3, h, w) -> mean over WIN-px windows of the share of 4-neighbour pairs more than SOFT apart in Oklab."""
    import torch.nn.functional as F
    lab = oklab(nat[0].permute(1, 2, 0), eps=1e-5)
    dy, dx = (lab[1:] - lab[:-1]).norm(dim=-1), (lab[:, 1:] - lab[:, :-1]).norm(dim=-1)
    e = ((dy > SOFT).float()[:, :-1] + (dx > SOFT).float()[:-1]) / 2
    return F.avg_pool2d(e[None, None], win, ceil_mode=True)[0, 0].mean()


def chroma(nat):
    """(1, 3, h, w) in [-1, 1] -> mean Oklab chroma"""
    return float(oklab(nat[0].permute(1, 2, 0)).float()[..., 1:].norm(dim=-1).mean())


def evaluate(model, lora, ema, ev, ev_y, k, target=None, forward=None, loss=None, gap_t=(GAP_T,), eval_t=EVAL_T):
    """EV [(id, array, caption)] and their tokens EV_Y; EMA the host copy swapped into LORA for the pass; TARGET
    (x_t, t, row) -> velocity in place of the flow target (a distilled run's teacher, whose loss is the score).
    FORWARD (x_t, t, y, row) and LOSS (v, target) replace iris.forward and the MSE for a run that conditions or
    weighs differently. -> (score, metrics), the score the mean loss. Beside the loss per t:
      edge_gap   the x0's edge share minus its real's at GAP_T (0 is real density); per t in GAP_T as `ladder`
      ongrid     the share of the velocity error that survives pooling to the native grid: the part a snap keeps
      x0_band    the x0's RMS error per BAND_NAMES band at t >= 0.5, where DMD reads its real score
      chroma_gap the x0's mean Oklab chroma minus its real's at t 0.8: an unguided score's saturation drift"""
    import torch
    import torch.nn.functional as F
    fwd = forward or (lambda xt, t, y, j: iris.forward(model, xt, t, y))
    mse = loss or F.mse_loss

    def swap():
        for p, e in zip(lora, ema):
            tmp = p.data.clone()
            p.data.copy_(e)
            e.copy_(tmp)
    swap()
    model.eval()
    ts = sorted(set(eval_t) | set(gap_t))
    loss_t, gaps, ongrid = {t: [] for t in eval_t}, {t: [] for t in gap_t}, {t: [] for t in eval_t}
    band, chg = {t: [] for t in eval_t if t >= 0.5}, []
    with torch.no_grad():
        for j, ((_, a, _), y) in enumerate(zip(ev, ev_y)):
            x = iris.up(a, k)
            xn = F.avg_pool2d(x, k)
            eps = torch.randn(x.shape, generator=torch.Generator("cuda").manual_seed(j), device="cuda")
            for t in ts:
                xt = (1 - t) * x + t * eps
                tt = torch.full((1,), t, device="cuda")
                v = fwd(xt, tt, y, j).float()
                goal = eps - x if target is None else target(xt, tt, j)
                nat = F.avg_pool2d((xt - t * v).clamp(-1, 1), k)
                if t in loss_t:
                    full = float(mse(v, goal))
                    loss_t[t].append(full)
                    ongrid[t].append(float(F.mse_loss(F.avg_pool2d(v, k), F.avg_pool2d(goal, k))) / max(full, 1e-12))
                if t in band:
                    band[t].append([float(b.pow(2).mean().sqrt()) for b in bands((nat - xn)[0])])
                if t == 0.8:
                    chg.append(chroma(nat) - chroma(xn))
                if t in gaps:
                    gaps[t].append(float(edge_share(nat) - edge_share(xn)))
    model.train()
    swap()
    m = {str(t): float(np.mean(v)) for t, v in loss_t.items()}
    m["edge_gap"] = float(np.mean(gaps[gap_t[0]]))
    if len(gap_t) > 1:
        m["ladder"] = {str(t): round(float(np.mean(v)), 4) for t, v in gaps.items()}
    m["ongrid"] = {str(t): round(float(np.mean(v)), 4) for t, v in ongrid.items()}
    m["x0_band"] = {str(t): [round(float(b), 4) for b in np.mean(v, 0)] for t, v in band.items()}
    if chg:
        m["chroma_gap"] = round(float(np.mean(chg)), 4)
    return float(np.mean([m[str(t)] for t in eval_t])), m


def pull(x0, pairs, k, ts=(0.5, 0.8, 0.9, 0.95)):  # DMD reads its real score at 0.7-0.95
    """Does the denoiser move a generated image towards the data? PAIRS [(rendition, real, tokens)], native arrays,
    the rendition a generator's take on that real (Turbo's SDEdit draws); X0 (x_t, t, y) -> the clean estimate.
    -> {t: (all, coarse, fine)}, the mean cosine of x0(rendition_t) - rendition with real - rendition, over the
    whole image, its 4x4 low-pass and the rest. This is the real score's half of DMD's direction, measured with no
    fake score: probes/dataward_cos.py found the loss does not rank real scores and this alignment does."""
    import torch
    import torch.nn.functional as F
    out = {t: [] for t in ts}
    with torch.no_grad():
        for j, (r, x, y) in enumerate(pairs):
            ru, xr = iris.up(r, k), iris.up(x, k)
            o = F.avg_pool2d(xr - ru, k)[0]
            eps = torch.randn(ru.shape, generator=torch.Generator("cuda").manual_seed(j), device="cuda")
            for t in ts:
                d = F.avg_pool2d(x0((1 - t) * ru + t * eps, t, y).float() - ru, k)[0]
                out[t].append((cos(d, o), cos(lp(d, 4), lp(o, 4)), cos(d - lp(d, 4), o - lp(o, 4))))
    return {t: tuple(round(float(v), 4) for v in np.mean(a, 0)) for t, a in out.items()}


# --- drawn images ----------------------------------------------------------------------------------------------------

STATS = ["dither", "log_colours", "soft", "edge", "isolated", "run_px", "Lrange", "chroma", "pal_gap", "hf"]


def pixel_stats(a):
    """Named numbers of a native RGB uint8 array (probes/critic_why.py's, which the bench's `named` column reads);
    alpha is dropped because the bench's reals and fakes are both composited RGB."""
    import torch

    from pad.gen.style import style
    a = a[..., :3]
    dith, n, soft, edge = style(a)
    lab = oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).numpy()
    q = a.astype(np.int32) @ np.array([65536, 256, 1])
    p = np.pad(q, 1, mode="edge")
    # a pixel unlike all four neighbours: the speckle that DDO's CFG 1 samples grew
    iso = ((q != p[:-2, 1:-1]) & (q != p[2:, 1:-1]) & (q != p[1:-1, :-2]) & (q != p[1:-1, 2:])).mean()
    runs = (q.shape[1] * q.shape[0]) / max(1, (np.diff(q, axis=1) != 0).sum() + q.shape[0])
    uniq = np.unique(lab.reshape(-1, 3), axis=0)
    if len(uniq) > 1:  # palette spacing: median distance from each colour to its nearest other
        # a tree, not the pairwise matrix: an unquantised student sample has 142,747 colours (228 GiB of matrix)
        from scipy.spatial import cKDTree
        gap = float(np.median(cKDTree(uniq).query(uniq, k=2)[0][:, 1]))
    else:
        gap = 0.0
    L = lab[..., 0]
    f = np.abs(np.fft.fftshift(np.fft.fft2(L - L.mean()))) ** 2
    h, w = L.shape
    yy, xx = np.ogrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    r = np.sqrt((yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2)
    hf = float(f[r > 0.5].sum() / max(f.sum(), 1e-9))  # luminance energy above half Nyquist (Ricker et al. 2022)
    return [dith, np.log(n), soft, edge, iso, runs, float(np.ptp(L)), float(np.linalg.norm(lab[..., 1:], axis=-1).mean()),
            gap, hf]


class Reference:
    """The reals' pixel statistics, computed once; `gap` reads draws against them."""

    def __init__(s, reals):
        s.X = np.array([pixel_stats(a) for a in reals])
        s.med = np.median(s.X, 0)
        s.iqr = np.maximum(np.subtract(*np.percentile(s.X, [75, 25], 0)), 1e-9)

    def gap(s, ims):
        """-> {stat: (median of the draws - the reals') / the reals' IQR}: 0 is real, +-1 is a quartile range off,
        so the stats compare to each other and a speckle drift (`isolated`) shows before the critics notice it"""
        d = (np.median([pixel_stats(a) for a in ims], 0) - s.med) / s.iqr
        return {nm: round(float(v), 3) for nm, v in zip(STATS, d)}


def variety(emb, col):
    """EMB [(seeds, d) unit SigLIP vectors] and COL [(seeds, 3) mean Oklab colours], one entry per prompt ->
    (SigLIP 1 - cos, colour distance), each the mean over prompts of the mean over seed pairs. Every quality score
    reads one seed a prompt, so a mode collapse onto one typical draw would read as a gain; this is what shows it."""
    import torch
    sv, cv = [], []
    for e, c in zip(emb, col):
        iu = torch.triu_indices(len(e), len(e), 1)
        sv.append(float((1 - e @ e.T)[iu[0], iu[1]].mean()))
        cv.append(float(torch.cdist(c, c)[iu[0], iu[1]].mean()))
    return float(np.mean(sv)), float(np.mean(cv))


def prompt(img, txt):
    """(n, d) image and (n, d) caption vectors, unit, row j the pair -> (mean pair cosine, R@1 among the n captions)"""
    import torch
    sim = img @ txt.T
    return float(sim.diag().mean()), float((sim.argmax(1) == torch.arange(len(img))).float().mean())


def finish_shift(raw, fin):
    """native uint8 arrays before and after the finish -> (share of pixels changed, mean Oklab move). A generator
    drifting off the grid or the palette makes the finish work harder before any critic sees it, and a finish
    that repaints a third of an image is hiding what the generator drew."""
    import torch
    sh, mv = [], []
    for a, b in zip(raw, fin):
        la, lb = (oklab(torch.from_numpy(x[..., :3].astype(np.float32) / 127.5 - 1)) for x in (a, b))
        d = (la - lb).norm(dim=-1)
        sh.append(float((d > 1e-3).float().mean()))
        mv.append(float(d.mean()))
    return float(np.mean(sh)), float(np.mean(mv))


# --- palettes --------------------------------------------------------------------------------------------------------

def matched(pred, missing, nq, m_cand=None):
    """Per row, the Hungarian-matched Oklab distance of each missing colour. pred (b, 32, 3); its first nq rows are
    the candidates, or the first m_cand when a baseline offers a whole palette (rectangular match)."""
    import torch
    from scipy.optimize import linear_sum_assignment
    out = []
    for j in range(len(pred)):
        m = int(nq[j]); c = m if m_cand is None else int(m_cand[j])
        d = torch.cdist(missing[j, :m], pred[j, :c])
        r, cc = linear_sum_assignment(d.detach().numpy())
        out.append(d[r, cc].mean())
    return torch.stack(out)


DUP = 0.02  # Oklab distance under which two palette colours are one to the eye (a third of SOFT)


def palette_stats(pal, n):
    """pal (b, 32, 3) Oklab, first n[j] rows real -> per row (near-duplicate share, L range, mean chroma). The
    near-duplicate share is the failure todo/192 names: three slots spent on one dark."""
    import torch
    out = []
    for p, m in zip(pal, n):
        c = p[:int(m)]
        d = torch.cdist(c, c) + torch.eye(len(c)) * 9
        out.append((float((d.min(1).values < DUP).float().mean()), float(c[:, 0].max() - c[:, 0].min()),
                    float(c[:, 1:].norm(dim=-1).mean())))
    return np.array(out)


def out_of_gamut(lab, tol=0.01):
    """(..., 3) Oklab -> share of colours no sRGB colour reproduces: the round trip through sRGB moves them"""
    return float(((oklab(from_oklab(lab)) - lab).norm(dim=-1) > tol).float().mean())

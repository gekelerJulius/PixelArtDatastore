"""Why the bench's SigLIP probe tells every arm from the reals (2026-10-27).

Every scene arm since 2026-10-20 sits at SigLIP 0.84-0.99, and so does gate 2's recon ceiling (scene128's own reals
through SANA's x0 at t 0.3 and the renderer, 0.929), whose composition and palette are the reals'. § 14ke cleared the
embedding path, but only through a twin-leaky score (0.092: each re-embedded real had its twin in the other class).
Here every arm is a known transform of the same 128 reals, scored by the bench's probe (logistic C=1 on SigLIP2
vectors) with each real and its transform kept in one fold (GroupKFold), so an identity transform reads 0.5 and
nothing inverts. Beside the AUC:
  changed   share of pixels that differ from the real
  vs_ident  the same probe against the reals re-embedded through the fakes' path, so the path is out of it
  shift_cos cosine of the arm's mean-vector shift to the reference generated arm's (REF)
  xfer      a probe trained on arm-vs-real, scored on REF-vs-real in held-out groups: does REF carry the arm's tell?

    python -m probes.siglip_why cpu                  # the CPU transforms of the reals
    LORA=... [SANA_TOP=1024] python -m probes.siglip_why sana   # SANA VAE and one-step x0 transforms (GPU)
    python -m probes.siglip_why vae [TOPS]           # DC-AE alone at larger canvases (CPU-safe)
    python -m probes.siglip_why score [ARM_DIR...]   # every arm under OUT, plus GEN and any dirs given
"""
import json
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")
OUT = os.environ.get("WHY_OUT", "scratchpad/siglip_why")
SB = "scratchpad/student_bench"
REF = f"{SB}/ft86150.6_pal"  # the gate-2 baseline: SANA LoRA + w3 0.6 + palette finish
GEN = [f"{SB}/{d}" for d in ("ft8615_raw", "ft86150.6_pal", "g2_s30m_T03_t0.3", "g2r_s30m_real_t0.3",
                             "g2r_s30m_soft_t0.3")]


def reals():
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        rows = pickle.load(fh)
    prompts = json.load(open(f"{BENCH}/prompts.json"))
    assert [r[0] for r in rows] == json.load(open(f"{BENCH}/real_ids.json")), "data.pkl is not in real_ids order"
    return [r[1][..., :3] for r in rows], [p[0] for p in prompts]


def lab(a):
    import torch

    from probes.pixcolor import oklab
    return oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1))


def rgb(lab_):
    from probes.pixcolor import from_oklab
    return ((from_oklab(lab_).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()


def snap(lab_, a):
    """Each pixel to the nearest colour the real itself uses, so a transform keeps the exact palette."""
    import torch

    from probes.pixcolor import kmeans, nearest
    cols = np.unique(a.reshape(-1, 3), axis=0)
    pal = lab(cols)[None]
    if len(cols) > 256:  # cdist over every colour of a 2000-colour scene is slow and the probe cannot see the gap
        pal = kmeans(lab(a).reshape(1, -1, 3), 256)
    return rgb(nearest(lab_.reshape(1, -1, 3).to(torch.float32), pal).reshape(lab_.shape))


def blurred(a, s):
    from probes.pix_render import blur
    return blur(lab(a).permute(2, 0, 1)[None], [s])[0].permute(1, 2, 0)


def down2(a):
    import torch.nn.functional as F
    h, w = a.shape[:2]
    x = F.avg_pool2d(lab(a).permute(2, 0, 1)[None], 2, ceil_mode=True)[0].permute(1, 2, 0)
    return x.repeat_interleave(2, 0).repeat_interleave(2, 1)[:h, :w]


def speckle(a, p, rng):
    """p of the pixels take a random 4-neighbour's colour: palette-legal isolated pixels."""
    h, w = a.shape[:2]
    out = a.copy()
    ys, xs = np.nonzero(rng.random((h, w)) < p)
    dy, dx = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])[rng.integers(4, size=len(ys))].T
    out[ys, xs] = a[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)]
    return out


def noisy(a, s, rng):
    import torch
    return lab(a) + torch.from_numpy(rng.normal(0, s, a.shape).astype(np.float32))


def save(name, ims):
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    o = np.empty(len(ims), object)
    o[:] = ims
    np.savez(f"{OUT}/{name}/samples.npz", **{name: o})
    print(f"wrote {name}", flush=True)


def cpu():
    import torch

    from probes import student_pal
    from probes.chroma_scale import scale
    from probes.iris_palsample import budget
    from probes.pixcolor import kmeans, nearest
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    ims, caps = reals()
    rng = np.random.default_rng(0)
    save("ident", ims)

    def quant(a, cap):
        x = lab(a).reshape(1, -1, 3)
        return rgb(nearest(x, kmeans(x, budget(cap))).reshape(a.shape))
    arms = {
        "chroma08": lambda a, c: scale(a, 0.8),
        "quant": quant,  # k-means at the prompt's budget alone: the finish without Potts or chroma
        "blur0.6_snap": lambda a, c: snap(blurred(a, 0.6), a),
        "blur1.0_snap": lambda a, c: snap(blurred(a, 1.0), a),
        "down2_snap": lambda a, c: snap(down2(a), a),
        "speckle5": lambda a, c: speckle(a, 0.05, rng),
        "noise0.02": lambda a, c: rgb(noisy(a, 0.02, rng)),  # off-palette fine noise, the soft image's small steps
        "noise0.02_snap": lambda a, c: snap(noisy(a, 0.02, rng), a),
    }
    for name, f in arms.items():
        if not os.path.exists(f"{OUT}/{name}/samples.npz"):
            save(name, [f(a, c) for a, c in zip(ims, caps)])
    if not os.path.exists(f"{OUT}/finish/samples.npz"):
        student_pal.main(f"{OUT}/ident", f"{OUT}/finish", f"{BENCH}/prompts.json")


def sana():
    """SANA's VAE alone (t 0: x0 is the encoded latent, decoded) and its one-step x0 at t, as gate 2's condition."""
    import torch

    from probes import sana_pairs
    from probes import sana_ft
    ims, caps = reals()
    pipe, dev = sana_pairs.setup()
    # the snapped VAE alone is 0.827 at TOP 512 and 0.655 at 1024: does the one-step x0 keep that at 1024?
    top = sana_ft.TOP
    for t in (0.0, 0.1, 0.3, 0.6):
        name = ("vae" if t == 0 else f"x0_{t}") + (f"_top{top}" if top != 512 else "")
        if os.path.exists(f"{OUT}/{name}/samples.npz"):
            continue
        g = torch.Generator(dev).manual_seed(0)
        soft = [torch.from_numpy(sana_pairs.x0(pipe, a, c, t, g, dev).astype(np.float32)) for a, c in zip(ims, caps)]
        save(name, [rgb(s) for s in soft])
        save(f"{name}_snap", [snap(s, a) for s, a in zip(soft, ims)])


def vae(tops="1024,2048"):
    """DC-AE alone (encode, decode, no transformer) at larger NEAREST canvases. At sana_ft's TOP 512, 54 of
    scene128's 128 reals get k 1, so one f32 latent holds 32x32 native pixels; this asks whether the snapped VAE's
    0.827 is that budget or the VAE itself. CPU-safe: no text encoder or transformer is loaded."""
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderDC

    from probes import sana_ft
    from probes.iris_palsample import oklab
    from pad import util
    dev = util.device()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    # bf16 because 2048's fp32 decode asked for 2 GB more than the card had; snapped, the dtype is invisible
    dt = torch.bfloat16 if os.environ.get("VAE_BF16") else torch.float32
    v = AutoencoderDC.from_pretrained(sana_ft.REPO, subfolder="vae").to(dev, dt).eval()
    dec = os.environ.get("DCAE_DEC", "")  # probes/dcae_dec.py's checkpoint: the fine-tuned decoder's arm
    if dec:
        v.decoder.load_state_dict(torch.load(dec, map_location="cpu")["dec"])
    ims, _ = reals()
    for top in map(int, tops.split(",")):
        name = f"vae_top{top}" + ("_" + os.path.basename(os.path.dirname(dec)) if dec else "")
        if os.path.exists(f"{OUT}/{name}_snap/samples.npz"):
            continue
        sana_ft.TOP = top
        soft = []
        for i, a in enumerate(ims):
            h, w = a.shape[:2]
            k = sana_ft.canvas(h, w)[0]
            H, W = sana_ft.ceil_grid(h * k), sana_ft.ceil_grid(w * k)
            x = torch.from_numpy(sana_ft.enlarge(a, k, H, W)).permute(2, 0, 1)[None].to(dev, dt)
            with torch.no_grad():
                im = v.decode(v.encode(x).latent).sample.clamp(-1, 1)  # scaling_factor cancels on a round trip
            top_, left = (H - h * k) // 2, (W - w * k) // 2
            im = F.avg_pool2d(im[..., top_:top_ + h * k, left:left + w * k], k)[0].permute(1, 2, 0)
            soft.append(oklab(im.float()).cpu())
            if i % 16 == 15:
                print(f"{name} {i + 1}/{len(ims)}", flush=True)
        save(name, [rgb(s) for s in soft])
        save(f"{name}_snap", [snap(s, a) for s, a in zip(soft, ims)])


def vectors(d):
    from probes import bench
    z = np.load(f"{d}/samples.npz", allow_pickle=True)
    arm = next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
    return list(z[arm]), bench.fake_vecs(d, arm, list(z[arm]))


def gauc(F, R, ref=None, scores=False):
    """Group-CV AUC of F against R (row i of each is image i), and with ref the transfer AUC: the fold's probe
    trained on F-vs-R scores ref-vs-R on held-out groups. scores=True also returns the out-of-fold scores, for an
    interval or a paired difference between two arms on the same reals."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    n = len(R)
    X, y, g = np.concatenate([F, R]), np.r_[np.ones(n), np.zeros(n)], np.r_[np.arange(n), np.arange(n)]
    s, sx = np.zeros(2 * n), np.zeros(2 * n)
    for tr, te in GroupKFold(5).split(X, y, g):
        m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
        s[te] = m.decision_function(X[te])
        if ref is not None:
            sx[te] = m.decision_function(np.concatenate([ref, R])[te])
    out = roc_auc_score(y, s), (roc_auc_score(y, sx) if ref is not None else float("nan"))
    return (*out, s) if scores else out


def score(extra=()):
    from probes import bench
    ims, _ = reals()
    R = bench.cache()["R"].astype(np.float32)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    _, Ri = vectors(f"{OUT}/ident")
    _, G = vectors(REF)
    dg = G.mean(0) - R.mean(0)
    dirs = sorted(f"{OUT}/{d}" for d in os.listdir(OUT) if os.path.exists(f"{OUT}/{d}/samples.npz"))
    print(f"{'arm':22s} {'changed':>8s} {'auc':>7s} {'vs_ident':>8s} {'shift':>7s} {'shift_cos':>9s} {'xfer':>7s}")
    for d in dirs + list(GEN) + list(extra):
        if not os.path.exists(f"{d}/samples.npz"):
            print(f"{os.path.basename(d):22s} missing")
            continue
        fk, F = vectors(d)
        changed = np.mean([(a.shape == r.shape) and (a != r).any(-1).mean() for a, r in zip(fk, ims)])
        a, x = gauc(F, R, G)
        ai, _ = gauc(F, Ri)
        df = F.mean(0) - R.mean(0)
        cos = float(df @ dg / (np.linalg.norm(df) * np.linalg.norm(dg) + 1e-9))
        print(f"{os.path.basename(d):22s} {changed:8.3f} {a:7.3f} {ai:8.3f} {np.linalg.norm(df):7.3f} {cos:9.3f} {x:7.3f}",
              flush=True)


if __name__ == "__main__":
    {"cpu": cpu, "sana": sana, "vae": vae, "score": lambda *a: score(a)}[sys.argv[1]](*sys.argv[2:])

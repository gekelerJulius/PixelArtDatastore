"""TODO 170(d)'s kill-gate: do Iris's own tokens tell bench256's fakes from their reals, and rank the fakes
the way SigLIP does? (d)'s critic is heads on these features (base weights, the caption in the trunk,
the image noised to t), so this is dino_c2st with that backbone: the yardstick is DINOv2-S's 0.964 AUC and
+0.29 rho with SigLIP within fakes. A backbone that does not beat DINO there is no reason to book (d).

    ./gpu-job.sh iris-c2st env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/iris_c2st.py
"""
import json
import pickle
import sys

import numpy as np

from probes.dino_c2st import ARM, BENCH, S, c2st

TAPS, TS = (8, 16, 24), (0.1, 0.3, 0.5)


def feats(arrs, caps):
    """-> {t: (n, 3 x hidden)} image tokens mean-pooled at each tap, one forward per image and t."""
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    from iris3b.registry import TEXT_ENCODERS

    from probes.iris_palsample import K
    from probes.iris_roundtrip import config, load
    cfg = config()
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
    ys = []
    with torch.no_grad():
        for i in range(0, len(caps), 8):
            e = enc.encode(caps[i:i + 8])
            ys += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]  # real tokens, as (d) feeds
    del enc
    torch.cuda.empty_cache()
    model = load(cfg).requires_grad_(False).to("cuda", torch.bfloat16).eval()
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]
    out = {t: [] for t in TS}
    g = torch.Generator("cuda").manual_seed(0)
    with torch.no_grad():
        for j, (a, y) in enumerate(zip(arrs, ys)):
            x = (torch.from_numpy(np.ascontiguousarray(a[..., :3])).cuda().permute(2, 0, 1).float() / 127.5 - 1)
            x = x.repeat_interleave(K, 1).repeat_interleave(K, 2)[None]
            for t in TS:
                for c in pos:
                    c.clear()
                xt = (1 - t) * x + t * torch.randn(x.shape, generator=g, device="cuda")
                f = model(xt.to(torch.bfloat16), torch.full((1,), t * 1000, device="cuda"), y[None].cuda(),
                          y_mask=torch.ones(1, len(y), dtype=torch.long, device="cuda"), capture=TAPS).features
                out[t].append(torch.cat([f[i].float().mean(1) for i in TAPS], 1)[0].cpu().numpy())
            if j % 64 == 0:
                print(f"iris {j}/{len(arrs)}", flush=True)
    return {t: np.stack(v) for t, v in out.items()}


def main():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from pad import db, dupes, util
    s = sys.argv[1] if len(sys.argv) > 1 else S
    fa = list(np.load(f"{s}/samples.npz", allow_pickle=True)[ARM])
    fcaps = [c for c, _, _ in json.load(open(f"{BENCH}/prompts.json"))]
    want = json.load(open(f"{BENCH}/real_ids.json"))
    d = {r[0]: r for r in pickle.load(open(f"{BENCH}/data.pkl", "rb"))}
    ids, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, want))})")
    ra = [d[int(i)][1] for i in ids]
    rcaps = [d[int(i)][2] for i in ids]
    lab = np.r_[np.ones(len(fa)), np.zeros(len(ra))]
    sv = np.r_[np.load(f"{s}/vecs.npz")[ARM].astype(np.float32), V.float().numpy()]
    s_s = c2st(sv, lab)
    print(f"siglip AUC {roc_auc_score(lab, s_s):.3f}", flush=True)
    for t, X in feats(fa + ra, fcaps + rcaps).items():
        s_i = c2st(X, lab)
        lo, hi = util.boot(roc_auc_score, lab, s_i)
        print(f"iris t={t}  AUC {roc_auc_score(lab, s_i):.3f} [{lo:.3f}, {hi:.3f}];  rho(iris, siglip) all "
              f"{spearmanr(s_i, s_s)[0]:+.2f}  fakes {spearmanr(s_i[lab == 1], s_s[lab == 1])[0]:+.2f}  "
              f"reals {spearmanr(s_i[lab == 0], s_s[lab == 0])[0]:+.2f}", flush=True)


if __name__ == "__main__":
    main()

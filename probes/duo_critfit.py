"""Are DUO's critics memorising their reals? Every hourly critic scores 128 training reals and the bench's 128
held-out reals (HOLD) through duo_cycle's loaders. AUC(train real vs held-out real) on the critic's own logit is 0.5
for a critic that learned what real pixel art is and rises as it learns these particular images; ADA's r_t (share of
reals scored real) on each side is the same question as StyleGAN2-ADA asks it. Overfit critics hand the generator a
gradient toward the training set, which duo_memo would see later as draws nearer their neighbours.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/duo_critfit.py
"""
import json
import pickle

import numpy as np

N = 128


def auc_ci(y, s, n=2000):
    from sklearn.metrics import roc_auc_score
    y, s, rng = np.asarray(y), np.asarray(s), np.random.default_rng(1)
    b = [roc_auc_score(y[k], s[k]) for k in (rng.integers(0, len(y), len(y)) for _ in range(n)) if 0 < y[k].mean() < 1]
    return roc_auc_score(y, s), np.quantile(b, .025), np.quantile(b, .975)


def main():
    import torch
    from pad import db
    from probes import duo_cycle as dc
    from probes import iris_caption as ic
    from probes.pix_adv import Sig
    torch.set_num_threads(12)
    hold = set(json.load(open("scratchpad/scene128/real_ids.json")))
    ids = [i for i in json.load(open("scratchpad/iris_caption/ids_128_512_4.json"))[ic.N_EVAL:] if i not in hold]
    pick = np.random.default_rng(0).choice(ids, 3 * N, replace=False).tolist()
    conn = db.connect()
    jobs = conn.execute(f"SELECT id, clean_path, '' FROM images WHERE id IN ({','.join(map(str, pick))})").fetchall()
    tr = [r[1] for r in map(ic.prepare, map(tuple, jobs)) if r is not None and r[1].shape[0] * r[1].shape[1] <= ic.AREA][:N]
    held = [r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    critics = dc.load_critics()
    sig = Sig("cpu")
    sig.m.float()
    st = dc.scores([dc.snap_real(a) for a in tr], critics, sig)
    sh = dc.scores([dc.snap_real(a) for a in held], critics, sig)
    print(f"{len(tr)} training reals vs {len(held)} held-out reals")
    for k in critics:
        out = []
        for j, crit in enumerate(("sig", "pix")):
            a, b = st[k][j], sh[k][j]
            auc, lo, hi = auc_ci([1] * len(a) + [0] * len(b), np.r_[a, b])
            out.append(f"{crit} AUC {auc:.3f} [{lo:.3f}, {hi:.3f}] r_t train {(a > 0).mean():.2f} held {(b > 0).mean():.2f}")
        print(f"{k:22s} " + "   ".join(out), flush=True)


if __name__ == "__main__":
    main()

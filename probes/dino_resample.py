"""TODO 170(c)'s kill-gate, no training: does DRL's reward point at the gap? DRL (arXiv 2606.19162)
fits a linear head on frozen DINOv2 against base samples, so its logit estimates log q/p_base, then
tunes the model toward p_base x exp(logit). Resampling a prompt's seeds by that weight draws from
that target without any tuning. If SigLIP and pixel C2ST do not move for the resampled pick, then
RL on the same reward has nothing to amortise.

The head is cross-fitted by prompt. Each fold's fakes are scored by a head that saw none of that
fold's prompts, and its reals are c2st_floor's other reals, never the bench's. Writes two
score_d128-ready dirs: `best` (argmax, lambda -> inf) and `sir` (one draw per prompt, weights
exp(logit), lambda 1).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/dino_resample.py scratchpad/iris_palsample/d128_r1_s4_pc
    sh scratchpad/score_d128.sh scratchpad/iris_palsample/d128_r1_s4_best   # reads ..._best_pc
"""
import os
import sys

import numpy as np

from probes.dino_c2st import feats

ARM, N = "pal_p0006_d80", 128


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pc = sys.argv[1]
    fa = list(np.load(f"{pc}/samples.npz", allow_pickle=True)[ARM])
    fv = np.load(f"{pc}/vecs.npz")[ARM]
    ra = list(np.load("scratchpad/matched256/realctl/samples.npz", allow_pickle=True)["ctl"])
    seeds = len(fa) // N  # iris_palsample's jobs are seed-major: row p + N*s
    X = feats(fa + ra)
    xf, xr = X[:len(fa)], X[len(fa):]
    prompt = np.arange(len(fa)) % N
    logit = np.zeros(len(fa))
    for k in range(4):
        te = prompt % 4 == k
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.1, class_weight="balanced"))
        m.fit(np.r_[xf[~te], xr], np.r_[np.ones((~te).sum()), np.zeros(len(xr))])
        logit[te] = -m.decision_function(xf[te])  # fakes are 1, so -decision is log-odds real
    L = logit.reshape(seeds, N)
    rng = np.random.default_rng(0)
    w = np.exp(L - L.max(0))
    pick = {"best": L.argmax(0),
            "sir": np.array([rng.choice(seeds, p=w[:, p] / w[:, p].sum()) for p in range(N)])}
    print(f"seeds {seeds}; logit spread within prompt (sd) {L.std(0).mean():.2f}, between {L.mean(0).std():.2f}; "
          f"seed 0 picked by best {np.mean(pick['best'] == 0):.2f}")
    base = pc[:-3] if pc.endswith("_pc") else pc
    for name, s in pick.items():
        idx = s * N + np.arange(N)
        out = f"{base}_{name}_pc"
        os.makedirs(out, exist_ok=True)
        np.savez(f"{out}/samples.npz", **{ARM: np.array([fa[i] for i in idx], dtype=object)})
        np.savez(f"{out}/vecs.npz", **{ARM: fv[idx]})
        print(name, "->", out)


if __name__ == "__main__":
    main()

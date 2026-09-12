"""Does a nonlinear head keep more good images at the same kept-set purity?

The yardstick is the three-tier target set on 2026-09-13: the training tier may
carry at most 2% bad, so a model is worth what share of the *good* images it
can keep under that cap. It is read on the uniform cards only - every other
stratum was drawn where some model was sure or unsure, so its reject rate is
the sampler's, not the corpus's. Each uniform card is scored by a fit that
never saw it: five folds over the uniform cards, each trained on every biased
card plus the other four folds.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_heads CACHE.npz [EXTRA.npz ...]

CACHE holds (ids, X, y, st) as `probes.suspects_rounds.cards` builds them; an
EXTRA holds (ids, V) and is appended as more columns, dropping cards it lacks.
"""
import sys

import numpy as np

CAPS = (0.02, 0.05)


def kept_at(p, y, cap):
    """Share of good images in the largest lowest-score prefix whose bad share <= cap."""
    o = np.argsort(p)
    bad = np.cumsum(y[o])
    n = np.arange(1, len(o) + 1)
    ok = np.flatnonzero(bad <= cap * n)
    return 0.0 if not len(ok) else (n[ok[-1]] - bad[ok[-1]]) / (y == 0).sum()


def logistic(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)) \
        .fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def gbm(Xtr, ytr, Xte):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05,
                                          early_stopping=True, random_state=0) \
        .fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def mlp(Xtr, ytr, Xte, seeds=5, epochs=40):
    """A seed ensemble of one-hidden-layer nets; the average is the score."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    xe = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=dev)
    out = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(xt.shape[1], 512),
                                  torch.nn.GELU(), torch.nn.Dropout(0.5),
                                  torch.nn.Linear(512, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
        for _ in range(epochs):
            net.train()
            for b in torch.randperm(len(xt), device=dev).split(256):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    net(xt[b])[:, 0], yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            out.append(torch.sigmoid(net(xe)[:, 0]).cpu().numpy())
    return np.mean(out, 0)


HEADS = {"logistic": logistic, "gbm": gbm, "mlp": mlp}


def oof(head, X, y, uni):
    from sklearn.model_selection import StratifiedKFold
    u = np.flatnonzero(uni)
    p = np.zeros(len(u))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(u, y[u]):
        train = np.ones(len(y), bool)
        train[u[te]] = False
        p[te] = head(X[train], y[train], X[u[te]])
    return p


def report(name, p, y, base=None, boots=2000):
    from sklearn.metrics import log_loss, roc_auc_score
    parts = [f"auc {roc_auc_score(y, p):.3f}", f"logloss {log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)):.3f}"]
    parts += [f"good kept @{c:.0%} bad {kept_at(p, y, c):.1%}" for c in CAPS]
    if base is not None:
        # paired bootstrap over uniform cards: the same resample scores both
        rng = np.random.default_rng(0)
        # @2% alone is too coarse to separate heads: ~20 bad cards decide where
        # the prefix last crosses the cap, and gbm's +33% came back [-6%, +67%].
        # AUC on the same resamples is the steadier paired read.
        d, a = [], []
        for _ in range(boots):
            k = rng.integers(0, len(y), len(y))
            d.append(kept_at(p[k], y[k], CAPS[0]) - kept_at(base[k], y[k], CAPS[0]))
            a.append(roc_auc_score(y[k], p[k]) - roc_auc_score(y[k], base[k]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        parts.append(f"vs logistic @2%: {np.mean(d):+.1%} [{lo:+.1%}, {hi:+.1%}]")
        lo, hi = np.percentile(a, [2.5, 97.5])
        parts.append(f"auc {np.mean(a):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  {name:<22} " + "  ".join(parts), flush=True)


def main():
    c = np.load(sys.argv[1])
    ids, X, y, st = c["ids"], c["X"], c["y"], c["st"]
    for extra in sys.argv[2:]:
        e = np.load(extra)
        row = {int(i): k for k, i in enumerate(e["ids"])}
        have = np.array([int(i) in row for i in ids])
        print(f"{extra}: {have.sum()}/{len(ids)} cards have it")
        ids, X, y, st = ids[have], X[have], y[have], st[have]
        X = np.hstack([X, e["V"][[row[int(i)] for i in ids]]])
    uni = np.char.endswith(st.astype(str), "random")
    print(f"{len(y)} cards, {uni.sum()} uniform ({y[uni].mean():.1%} reject), {X.shape[1]} features")
    base = None
    for name, head in HEADS.items():
        p = oof(head, X, y, uni)
        report(name, p, y[uni], base)
        if base is None:
            base = p


if __name__ == "__main__":
    main()

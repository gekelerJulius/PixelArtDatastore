"""Does the student's text encoder know less about the picture than Iris's? (todo 174, 2026-10-26)

With Iris's layout kept to t 0.6, the student's prompt following goes from R@1 0.48 to 0.91 (time-budget.md), so
the gap sits in the high-t layout, where only the text says what goes where. The student reads captions through
Qwen3-Embedding-0.6B (two layers, layer-normed and averaged); Iris reads them through Qwen3-VL-4B, the captioner's
own family, over twelve layers. Re-caching 1.36M captions with the 4B is ~3 h of card and ~390 GB, so this is the
kill-gate first: a ridge from each encoder's mean-pooled caption states to the image's stored SigLIP2 vector, scored
by retrieval among the held-out images. It reads information content, not how a DiT uses per-token states, so a
tie says the encoder is not the bottleneck and a big gap says it is worth an arm. CPU only: no card needed.

    env CUDA_VISIBLE_DEVICES= PAD_DEVICE=cpu .venv/bin/python -m probes.text_probe
"""
import os
import time

import numpy as np

N = int(os.environ.get("N", "3000"))
N_TEST = int(os.environ.get("N_TEST", "1000"))
OUT = os.environ.get("OUT", "scratchpad/text_probe")


def rows():
    """-> (ids, captions, siglip2 image vectors) for N live, gated, qwen3-vl-captioned rows, a fixed sample."""
    from pad import db, pg
    con = db.connect()
    rs = con.execute(
        f"SELECT i.id, c.text, e.v FROM images i TABLESAMPLE SYSTEM (0.5) REPEATABLE (7)"
        f" JOIN captions c ON c.image_id = i.id AND c.model = 'qwen3-vl'"
        f" JOIN emb_image e ON e.image_id = i.id"
        f" WHERE i.state = 'live' AND {pg.gate_sql()} ORDER BY i.id LIMIT {N}").fetchall()
    v = np.stack([np.asarray(r[2].to_list() if hasattr(r[2], "to_list") else r[2], np.float32) for r in rs])
    return [r[0] for r in rs], [r[1] for r in rs], v / np.linalg.norm(v, axis=1, keepdims=True)


def student(caps, every=False):
    """Mean-pooled states exactly as the student caches them (student.text_cache: layers 14 and 21, layer-normed).
    every: also each hidden layer alone, so a 4B win is not just the two layers the student happened to pick."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    from probes.student import N_TXT, TEXT_LAYERS, TEXT_MODEL, TXT_DIM
    tok, m = AutoTokenizer.from_pretrained(TEXT_MODEL), AutoModel.from_pretrained(TEXT_MODEL).eval()
    out, per = [], []
    with torch.no_grad():
        for i in range(0, len(caps), 32):
            b = tok(caps[i:i + 32], padding=True, truncation=True, max_length=N_TXT, return_tensors="pt")
            hs = m(**b, output_hidden_states=True).hidden_states
            e = sum(F.layer_norm(hs[k].float(), (TXT_DIM,)) for k in TEXT_LAYERS) / len(TEXT_LAYERS)
            mk = b["attention_mask"].unsqueeze(-1).float()
            out.append(((e * mk).sum(1) / mk.sum(1)).numpy())
            if every:
                per.append(np.stack([((h.float() * mk).sum(1) / mk.sum(1)).numpy() for h in hs[1:]], 1))
    res = {"student_0.6B": np.concatenate(out)}
    if every:
        x = np.concatenate(per)
        res |= {f"student_0.6B_L{k + 1}": x[:, k] for k in range(0, x.shape[1], 3)}
    return res


def iris(caps):
    """Mean-pooled per-layer states from Iris's own encoder and template, fp32 on the CPU (no bf16 units here).
    -> one array per hidden layer, plus their layer-normed average (what an adapter could at least do)."""
    import torch
    import torch.nn.functional as F

    import iris3b.text  # noqa: F401  (registers the encoder)
    from iris3b.registry import TEXT_ENCODERS
    from probes import iris_caption
    cfg = iris_caption.config()
    cfg.text_encoder.dtype = "float32"
    # it pads every caption to max_length (300) and these average ~35 tokens: the decoder is causal and the padding
    # sits to the right, so cutting it to this sample's longest caption changes no real token's state and is ~5x
    from transformers import AutoTokenizer
    longest = max(len(t) for t in AutoTokenizer.from_pretrained(cfg.text_encoder.pretrained)(caps)["input_ids"])
    cfg.text_encoder.max_length = min(cfg.text_encoder.max_length, longest + 16)
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cpu")
    layers, out, t0 = list(cfg.text_encoder.hidden_layers), [], time.time()
    with torch.no_grad():
        for i in range(0, len(caps), 8):
            e = enc.encode(caps[i:i + 8])  # embeddings (B, L, 12, D), mask (B, L)
            mk = e.mask.unsqueeze(-1).unsqueeze(-1).float()
            out.append(((e.embeddings.float() * mk).sum(1) / mk.sum(1)).numpy())
            if i % 400 == 0:
                print(f"iris text {i}/{len(caps)} {time.time() - t0:.0f}s", flush=True)
    x = np.concatenate(out)  # (n, 12, D)
    res = {f"iris_4B_L{k}": x[:, j] for j, k in enumerate(layers)}
    res["iris_4B_mean12"] = F.layer_norm(torch.from_numpy(x), (x.shape[-1],)).mean(1).numpy()
    return res


def score(x, y, n_test, seed=0):
    """Ridge (alpha by CV on the training rows) text -> image vector; per-test-row rank of its own image among the
    test images by cosine. -> (R@1 hits, R@5 hits, reciprocal ranks) per test row, for paired bootstraps."""
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    tr, te = slice(0, len(x) - n_test), slice(len(x) - n_test, len(x))
    sc = StandardScaler().fit(x[tr])
    r = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(sc.transform(x[tr]), y[tr])
    p = r.predict(sc.transform(x[te]))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    s = p @ y[te].T
    rank = (s > s.diagonal()[:, None]).sum(1)
    return rank == 0, rank < 5, 1 / (rank + 1), float(r.alpha_)


def main():
    os.makedirs(OUT, exist_ok=True)
    f = f"{OUT}/feats.npz"
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        y, feats = z["y"], z["feats"].item()
    else:
        ids, caps, y = rows()
        print(f"{len(ids)} rows, mean caption {np.mean([len(c) for c in caps]):.0f} chars", flush=True)
        rng = np.random.default_rng(0)  # the held-out split must not follow id order (sources cluster by id)
        o = rng.permutation(len(ids))
        caps, y = [caps[i] for i in o], y[o]
        feats = student(caps)
        print("student done", flush=True)
        feats |= iris(caps)
        np.savez(f, y=y, feats=np.array(feats, dtype=object))
    if "student_0.6B_L1" not in feats:  # the controls, added after the first run (same rows: the sample is seeded)
        ids, caps, _ = rows()
        o = np.random.default_rng(0).permutation(len(ids))
        feats |= student([caps[i] for i in o], every=True)
        np.savez(f, y=y, feats=np.array(feats, dtype=object))
    # the 4B is 2,560 wide against 1,024: a seeded random projection to the student's width takes the ridge's extra
    # room away, so what is left is information, not dimensions
    w = feats["student_0.6B"].shape[1]
    for k in [k for k in feats if k.startswith("iris_4B_L")]:
        x = feats[k]
        feats[f"{k}_rp{w}"] = x @ np.random.default_rng(2).standard_normal((x.shape[1], w)).astype(np.float32)
    res = {k: score(v, y, N_TEST) for k, v in feats.items()}
    base = res["student_0.6B"]
    rng = np.random.default_rng(1)
    bs = rng.integers(0, N_TEST, (2000, N_TEST))
    print(f"{'arm':18s} {'R@1':>6s} {'R@5':>6s} {'MRR':>6s} {'alpha':>8s}  dR@1 vs student [95% CI]")
    for k, (h1, h5, rr, a) in res.items():
        d = (h1.astype(float) - base[0])[bs].mean(1)
        print(f"{k:18s} {h1.mean():6.3f} {h5.mean():6.3f} {rr.mean():6.3f} {a:8.0f}  "
              f"{d.mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")


if __name__ == "__main__":
    main()

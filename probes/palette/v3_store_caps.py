"""todo 222 A, the home half: the whole images the Kaggle captioner has not reached keep the home store's caption.
The order (v3_captions.py rows) left whole images for the store's text once the home box was up (owner 2026-12-18), and
on 2026-12-21 caps.npz held 804,110 rows: the bench and 0.298 of training. A whole row's store caption describes its
own pixels (a window's does not: the store captions the image, so windows stay the captioner's). Run on the home box,
where the store is, from the repo root:

  stats  (CPU)  per store model: whole rows it covers that caps.npz lacks, and on up to N rows that have both, how well
                each text finds its own image among the N by SigLIP2 (R@1 and the paired cosine with a bootstrap 95%
                CI), against the Kaggle caption (Qwen3-VL-4B q4, the bake-off's pick), plus examples side by side
  merge  (CPU)  HF's caps.npz plus, for each whole training row without a caption (held rows are left as they are, so
                held CE and the evals read the same inputs as run4's), the first of MODELS that has one -> OUT
                (pad.gen.words.build: medium words stripped), and the added rows in OUT's stem + _store_rows.npy, so a
                later read can split by source

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/v3_store_caps.py stats --data scratchpad/v3 \
        --caps scratchpad/v3/caps_hf.npz
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/v3_store_caps.py merge --data scratchpad/v3 \
        --caps scratchpad/v3/caps_hf.npz --models qwen3-vl --out scratchpad/v3/caps.npz
"""
import argparse
import sys

import numpy as np


def store(models, ids):
    """-> {model: {image_id: text}} for IDS, from the live store's captions"""
    from pad import db
    conn = db.connect()
    want, out = set(ids.tolist()), {m: {} for m in models}
    for m in models:
        for i, t in conn.execute("SELECT image_id, text FROM captions WHERE model = ?", (m,)):
            if i in want and t and t.strip():
                out[m][i] = t.strip()
    return out


def load(a):
    from pad.gen.words import Captions
    ids, kind = np.load(f"{a.data}/ids.npy"), np.load(f"{a.data}/kind.npy").astype(bool)
    caps = Captions(a.caps)
    whole = np.flatnonzero(~kind)
    return ids, whole, caps


def stats(a):
    from pad import db
    from pad.gen.words import siglip_text
    ids, whole, caps = load(a)
    whole_sig = np.load(f"{a.data}/has_sig.npy").astype(bool)
    models = [m for m, in db.connect().execute("SELECT DISTINCT model FROM captions")]
    print(f"whole rows {len(whole)}, of them with a Kaggle caption {caps.has(whole).sum()}; store models {models}",
          flush=True)
    S = store(models, ids[whole])
    have = caps.has(whole)
    sig = np.load(f"{a.data}/sig.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    for m in models:
        on = np.array([ids[r] in S[m] for r in whole])
        print(f"\n{m}: {on.sum()} whole rows; {(on & ~have).sum()} of them lack a Kaggle caption "
              f"({(on & ~have).sum() / max((~have).sum(), 1):.1%} of the uncaptioned whole rows)", flush=True)
        both = whole[on & have & whole_sig[whole]]  # rows with a stored image vector to find
        if len(both) < 50:
            continue
        rows = np.sort(rng.choice(both, min(a.n, len(both)), replace=False))
        img = np.asarray(sig[rows], np.float32)
        img /= np.linalg.norm(img, axis=1, keepdims=True) + 1e-8
        tk, ts = caps.get(rows), [S[m][ids[r]] for r in rows]
        res = {}
        for name, txt in (("kaggle", tk), (m, ts)):
            t = siglip_text(txt)
            sim = t @ img.T
            res[name] = (np.diag(sim), (sim.argmax(1) == np.arange(len(rows))).mean())
        d = res[m][0] - res["kaggle"][0]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"  on {len(rows)} rows with both: R@1 kaggle {res['kaggle'][1]:.3f}, {m} {res[m][1]:.3f}; own-image "
              f"cosine {m} - kaggle {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]; "
              f"words a caption kaggle {np.mean([len(x.split()) for x in tk]):.1f}, "
              f"{m} {np.mean([len(x.split()) for x in ts]):.1f}", flush=True)
        for r, x, y in list(zip(rows, tk, ts))[:a.show]:
            print(f"  row {r}\n    kaggle: {x[:200]}\n    {m}: {y[:200]}", flush=True)


def merge(a):
    from pad.gen.words import build
    ids, whole, caps = load(a)
    models = a.models.split(",")
    S = store(models, ids[whole])
    out = dict(zip(caps.rows.tolist(), caps.get(caps.rows)))  # build strips medium words again: idempotent
    added = {m: 0 for m in models}
    held = np.load(f"{a.data}/side.npz")["held2"]  # one3.Data's held split: every held read keeps its inputs as they were
    for r in whole[~caps.has(whole) & ~held[whole]]:
        for m in models:
            if (t := S[m].get(int(ids[r]))):
                out[int(r)] = t; added[m] += 1
                break
    new = np.array(sorted(set(out) - set(caps.rows.tolist())), np.int64)
    build(out, a.out)
    np.save(a.out.removesuffix(".npz") + "_store_rows.npy", new)
    print(f"{len(caps)} Kaggle captions + {len(new)} store captions {added} -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "merge"])
    ap.add_argument("--data", default="scratchpad/v3")
    ap.add_argument("--caps", default="scratchpad/v3/caps_hf.npz", help="HF's caption cache, as fetched")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--models", default="qwen3-vl", help="merge: store models in priority order, comma-separated")
    ap.add_argument("--out", default="scratchpad/v3/caps.npz")
    a = ap.parse_args()
    sys.path[:0] = ["."]
    {"stats": stats, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    main()

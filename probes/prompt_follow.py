"""Does a sample show what its prompt asked for, as well as the real the prompt was
written from? Both critics (c2st.py) ask "is this one of ours", and a generator that
draws a convincing pixel-art cat for "a red dinosaur" passes them, so neither one
measures prompt following.

Each prompt's subject paragraph goes through the SigLIP text tower. The sample's
image vector is scored against it, and so is the stored vector of the matched real,
the image whose caption the prompt is. That gives two numbers per arm:
  * R@1 / mean rank of the right prompt among all 64, for fakes against reals
    (the reals' figure is the ceiling: the captions were written from them);
  * the paired cos(image, own prompt) of fake minus real, with a CI.
The style line is a second kind of prompt: its words are terciles of the matched
real's own `iris_caption.style` numbers, so the Spearman of each number across the
64 fake/real pairs says whether a sample moves with what its style words asked.

  taskset -c 8-19 env PAD_DEVICE=cpu python probes/prompt_follow.py \
      scratchpad/iris_palsample/diag_cfg3/vecs.npz scratchpad/matched/tags2.json snap pal

The fake vectors are siglip2's image tower (iris_palsample.score), the reals are
`emb_image`, and the text is `pixel_nouns`' tower, which reads `emb_image` better
than siglip2's own on whole captions (docs/measured/embedder.md § 14gh).
"""
import json
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH")  # probes/bench256.py's dir: its real_ids.json and style.pkl
REAL_IDS = f"{BENCH}/real_ids.json" if BENCH else "scratchpad/matched/real_ids.json"
HELD = 64  # bench256's first 64 are the LoRA's held-out rows, the rest it trained on
STYLE = {"dither": 0, "colours": 1, "soft": 2, "edge": 3}  # iris_caption.style's tuple


def ranks(V, T):
    """1-based rank of each row's own prompt among all prompts, by cosine."""
    S = V @ T.T
    return 1 + (S > S[np.arange(len(S)), np.arange(len(S))][:, None]).sum(1)


def main():
    from scipy.stats import bootstrap, spearmanr

    from pad import db, dupes, embed, util
    from probes import iris_caption as ic
    vecs, prompts, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    caps = [p[0].split("\n\n")[0] for p in json.load(open(prompts))]  # the subject; 64 tokens hold little more
    T = embed.query_text(caps, model_name="pixel_nouns")
    want = json.load(open(REAL_IDS))
    ids, V = dupes.vectors(db.connect(), device="cpu", where=f"image_id IN ({','.join(map(str, want))})", live=False)
    at = {int(i): k for k, i in enumerate(ids)}
    R = V.float().numpy()[[at[i] for i in want]]
    z = np.load(vecs)
    S = np.load(vecs.replace("vecs.npz", "samples.npz"), allow_pickle=True)
    with open(f"{BENCH or os.path.dirname(ic.DATA)}/style.pkl", "rb") as fh:
        got = pickle.load(fh)
    rs = np.array([got[i] for i in want])
    rr = ranks(R, T)
    cr = (R * T).sum(1)
    print(f"real      R@1 {np.mean(rr == 1):.3f}  R@5 {np.mean(rr <= 5):.3f}  mean rank {rr.mean():5.1f}  cos {cr.mean():.4f}")
    for arm in arms:
        F = z[arm].astype(np.float32)
        F /= np.linalg.norm(F, axis=1, keepdims=True)
        fr, cf = ranks(F, T), (F * T).sum(1)
        lo, hi = util.boot(lambda d: d.mean(), cf - cr)
        st = np.array([ic.style(a) for a in S[arm]])
        rho = []
        for k, c in STYLE.items():
            lo_, hi_ = util.boot(lambda x, y: spearmanr(x, y)[0], st[:, c], rs[:, c])
            rho.append(f"{k} {spearmanr(st[:, c], rs[:, c])[0]:+.2f} [{lo_:+.2f}, {hi_:+.2f}]")
        rho = "  ".join(rho)
        print(f"{arm:8s}  style rho vs real  {rho}")
        print(f"{arm:8s}  R@1 {np.mean(fr == 1):.3f}  R@5 {np.mean(fr <= 5):.3f}  mean rank {fr.mean():5.1f}  "
              f"cos {cf.mean():.4f}  fake-real {np.mean(cf - cr):+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
        if len(F) > HELD:  # memorisation: does a training caption pull its own image back closer than a held-out one?
            own = (F * R).sum(1)
            ci = bootstrap((own[HELD:], own[:HELD]), lambda a, b, axis: a.mean(axis) - b.mean(axis),  # unpaired: 192 vs 64
                           random_state=0).confidence_interval
            lo, hi = ci.low, ci.high
            print(f"{arm:8s}  cos to own real: trained-on {own[HELD:].mean():.4f}  held out {own[:HELD].mean():.4f}  "
                  f"gap {own[HELD:].mean() - own[:HELD].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)


if __name__ == "__main__":
    main()

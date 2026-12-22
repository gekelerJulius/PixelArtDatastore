"""Gate T6: does a hierarchy of merged tokens compress below T5's per-pixel code? (2026-10-29,
docs/generation/multiref-and-tokens.md § T6)

T5's 2x2 tokens (pattern plus each new slot's role: same as left, one of the 5 nearest shades, copied from above,
or FAR) are written as one character each. A row of blocks is one word. BPE (HF tokenizers) learns merges on T0's
1,500 fit scenes and is scored on its 500 eval scenes. The merges are horizontal only, so this is a lower bound on
what a 2-D hierarchy would buy. Scenes over MAX_PAL colours are skipped and counted. Cost is the zero-order entropy of the token stream, plus each FAR's palette pointer
at its own entropy, which no merge can remove. It also ranks each FAR colour by distance to a 1/4-scale
layout (each 4x4 cell's Oklab mean), which is how well a renderer given an Iris draft could point. T5's yardstick is 1.58 bits/px per pixel.

    taskset -c 0-7 env OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python probes/bpe_tokens.py
"""
import os
import pickle
from collections import Counter

import numpy as np

from probes.bind_tokens import MAX_PAL, H, code

VOCABS = [int(v) for v in os.environ.get("VOCABS", "4096,16384,65536").split(",") if v]


def main():
    from tokenizers import Tokenizer, models, trainers

    from probes import student as s
    with open(s.SCENES, "rb") as fh:
        rs = pickle.load(fh)
    pick = np.random.default_rng(0).choice(len(rs), 2000, replace=False)
    ims = [rs[i][1][..., :3] for i in pick]
    del rs
    ids, rows, far, px, skip, lay = {}, ([], []), Counter(), 0, [0, 0], Counter()
    for k, a in enumerate(ims):
        if min(a.shape[:2]) < 2:
            continue
        ev = k >= 1500
        try:
            c = code(a)
        except ValueError:
            skip[ev] += 1
            continue
        if ev:
            far.update({r: v for r, v in c[3].items() if r < 0 and r != -1000 or r >= 6})
            px += c[4].size * 4
            lay.update(c[5])
        for row in c[4]:
            rows[ev].append("".join(chr(0x4E00 + ids.setdefault(int(x), len(ids))) for x in row))
        if k % 250 == 0:
            print(f"{k}/{len(ims)}, {len(ids)} 2x2 tokens", flush=True)
    assert len(ids) < 20000  # the CJK block the characters are drawn from
    hf, nf = H(far)
    far_bits = hf * nf / px
    base = Counter(ch for r in rows[1] for ch in r)
    hb, nb = H(base)
    nl = sum(lay.values())
    print(f"FAR colour's rank by distance to the 1/4 layout: " + "  ".join(
        f"top{k}:{sum(v for r, v in lay.items() if r < k) / nl:.3f}" for k in (1, 2, 5, 10))
          + f"  entropy {H(lay)[0]:.2f} bits (index alone {hf:.2f})")
    print(f"skipped over {MAX_PAL} colours: fit {skip[0]}, eval {skip[1]}")
    print(f"{len(ids)} distinct 2x2 tokens; FAR pointers {nf / px:.4f}/px at {hf:.2f} bits = {far_bits:.3f} bits/px")
    print(f"no merges     tokens/px {nb / px:.4f}  {hb:.2f} bits/token  total {hb * nb / px + far_bits:.3f} bits/px")
    for V in VOCABS:
        tok = Tokenizer(models.BPE())
        tok.train_from_iterator(rows[0], trainers.BpeTrainer(vocab_size=V, initial_alphabet=list(
            {ch for r in rows[0] + rows[1] for ch in r}), limit_alphabet=20000, show_progress=False))
        cnt = Counter(t for e in tok.encode_batch(rows[1]) for t in e.ids)
        h, n = H(cnt)
        lens = Counter(len(t) for t in tok.get_vocab())
        print(f"V={V:>6}  tokens/px {n / px:.4f}  {h:.2f} bits/token  total {h * n / px + far_bits:.3f} bits/px  "
              f"token widths (blocks) p50 {np.median([len(e) for e in tok.get_vocab()]):.0f} max {max(lens)}",
              flush=True)


if __name__ == "__main__":
    main()

"""A linear mix of As forked from one checkpoint: model soup (Wortsman 2022) and task arithmetic (Ilharco 2023).
out = sum w_i ck_i on the net and the EMA; the rest of the checkpoint is the first one's. Weights summing to 1 keep
the scale: soup5 = 0.5 hold1last + 0.5 malis7; hold1last + 0.5 (malis7 - hold1) = 1 last, 0.5 malis7, -0.5 best.

taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python -m probes.palette.soup OUT.pt W:A.pt W:B.pt ..."""
import sys


def main(out, *terms):
    import torch
    ws, cks = zip(*((float(w), torch.load(p, map_location="cpu", weights_only=False))
                    for w, p in (t.split(":", 1) for t in terms)))
    assert abs(sum(ws) - 1) < 1e-6, ws
    res = cks[0]
    for k in ("net", "ema"):
        assert all(c[k].keys() == res[k].keys() for c in cks), k
        res[k] = {n: sum(w * c[k][n] for w, c in zip(ws, cks)) if v.is_floating_point() else v
                  for n, v in res[k].items()}
    torch.save(res, out)


if __name__ == "__main__":
    main(*sys.argv[1:])

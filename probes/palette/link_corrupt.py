# Corruption model for training stage B on A-like links: flip real cut links to joins (leaks, rate p) and real joins to cuts
# (rate q), and find the (p, q) whose region statistics match A's drawn maps (link_errors.summary on an eval dump).
# CPU: .venv/bin/python probes/palette/link_corrupt.py <links_<step>.npz> [p,p,...] [q,q,...]
import sys
import numpy as np
from link_errors import summary

KEYS = ("area_1-1", "area_2-4", "area_5-16", "area_17-64", "area_65-255", "area_256-")


def corrupt(real, v, p, q, rng):
    u = rng.random(real.shape)
    return np.where(real, u >= q, u < p) & v


def main():
    z = np.load(sys.argv[1])
    real, drawn, v = z["real"], z["drawn"], z["valid"]
    target = summary(drawn, real, v)
    rng = np.random.default_rng(0)
    print("target (A drawn):", "  ".join(f"{k} {target[k]:.4f}" for k in KEYS + ("regions_per_win",)), flush=True)
    rows = []
    P = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.0, 0.005, 0.01, 0.02, 0.04, 0.08]
    Q = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0, 0.005, 0.01, 0.02, 0.04]
    for p in P:
        for q in Q:
            s = summary(corrupt(real, v, p, q, rng), real, v)
            d = sum(abs(s[k] - target[k]) for k in KEYS) + abs(s["regions_per_win"] - target["regions_per_win"]) / 150
            rows.append((d, p, q, s))
            print(f"p {p:.3f} q {q:.3f}  dist {d:.4f}  " + "  ".join(f"{k} {s[k]:.4f}" for k in KEYS)
                  + f"  regions {s['regions_per_win']:.1f}", flush=True)
    d, p, q, _ = min(rows, key=lambda r: r[0])
    print(f"best p {p} q {q} (dist {d:.4f})")


if __name__ == "__main__":
    main()

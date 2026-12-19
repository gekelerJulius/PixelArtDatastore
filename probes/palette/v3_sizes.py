"""v3's rows by drawn size: the share of windows and whole images whose long side is under 32 and 48 px, the size
below which Eagle2.5 out-captioned qwen3-vl (§ 2d, § 14ch). Quoted in todo 222's captioner lineup.

    python probes/palette/v3_sizes.py --data V3   # the directory with index.npy (offset, n, h, w) and kind.npy
"""
import argparse

import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    a = p.parse_args()
    ix = np.load(f"{a.data}/index.npy", mmap_mode="r")
    kind = np.asarray(np.load(f"{a.data}/kind.npy", mmap_mode="r"))
    side = np.maximum(ix[:, 2], ix[:, 3])
    for k, name in ((0, "whole"), (1, "window")):
        s = side[kind == k]
        print(f"{name}: {len(s)} rows, under 32 px {np.mean(s < 32):.4f}, under 48 px {np.mean(s < 48):.4f}, "
              f"long side p5/p50 {np.percentile(s, 5):.0f}/{np.percentile(s, 50):.0f}")
    print(f"all rows under 32 px: {np.mean(side < 32):.4f}")

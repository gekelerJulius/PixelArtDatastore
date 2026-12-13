# Speed pass (2026-11-22): scene_prior.Data.batch quantises each palette to the 1024 codes with a CPU cdist, 13% of the
# colour net's train step. The same argmin on the card: how many used slots get a different code, and the ms per batch.
import time

import numpy as np
import torch

KC = torch.from_numpy(np.load("scratchpad/scene_prior/cap/colour_k1024.npy"))
P = np.load("scratchpad/s64b/pals.npy", mmap_mode="r")
torch.set_num_threads(4)
rows = np.random.default_rng(0).choice(len(P), 128 * 400, replace=False)
diff, n, tc, tg = 0, 0, 0.0, 0.0
KCg = KC.cuda()
for i in range(0, len(rows), 128):
    lab = torch.from_numpy(P[np.sort(rows[i:i + 128])][..., 1:].astype(np.float32))
    t = time.time()
    a = torch.cdist(lab, KC[None].expand(len(lab), -1, -1)).argmin(-1)
    tc += time.time() - t
    t = time.time()
    b = torch.cdist(lab.cuda(), KCg[None].expand(len(lab), -1, -1)).argmin(-1).cpu()
    tg += time.time() - t
    diff, n = diff + int((a != b).sum()), n + a.numel()
print(f"codes on the card: {diff} of {n} slots differ ({diff / n:.2e}); cpu {tc / 400 * 1000:.1f} ms, card {tg / 400 * 1000:.1f} ms a batch of 128")

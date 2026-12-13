"""Training rows as the critics see them: native, and snapped to Train.ncol_cap colours as the rollout's fakes are,
so a colour count past what a fake can draw is not a tell no update could remove (TODO 184)."""
import numpy as np


def snap(nat, n):
    """(b, 3, h, w) -> the same on an N-colour k-means palette, straight-through: the critic sees exact colours, the
    gradient the soft ones."""
    from pad.gen.colour import from_oklab, kmeans, nearest, oklab
    lab = oklab(nat.detach().permute(0, 2, 3, 1))
    hard = from_oklab(nearest(lab.reshape(1, -1, 3), kmeans(lab.reshape(1, -1, 3), n))).reshape(lab.shape)
    return nat + (hard.permute(0, 3, 1, 2) - nat).detach()


class Reals:
    """Rows TR [(id, array, caption)], each served as (3, h, w) [-1, 1] on the card."""

    def __init__(self, tr, cap):
        self.tr, self.cap, self.snapped = tr, cap, {}

    def __call__(self, i):
        import torch
        a = self.snapped.get(i, np.ascontiguousarray(self.tr[i][1][..., :3]))
        x = torch.from_numpy(a).cuda().permute(2, 0, 1).float() / 127.5 - 1
        if i not in self.snapped and len(np.unique(a.reshape(-1, 3), axis=0)) > self.cap:
            # uint8, and only the 38% that change: a float copy of every row drawn over a run is ~30 GB of host RAM
            x = ((snap(x[None], self.cap)[0] + 1) * 127.5).round().clamp(0, 255)
            self.snapped[i] = x.byte().permute(1, 2, 0).cpu().numpy()
            x = x / 127.5 - 1
        return x

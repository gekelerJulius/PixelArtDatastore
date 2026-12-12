# The FD floor at the bench's n: 256 real training windows (exit 2's dump, s64r9D4) scored by the eval's own suite
# against the 256 bench reals, three disjoint sets, so the model's dino_fd32 / clip_fd32 read against real-vs-real
# at the same n (FD is biased by n; the 7.9 floor was 128 reals). Run with the trainer's env (queue119.sh).
import pickle, sys
import numpy as np

sys.path[:0] = [".", "scratchpad", "probes/palette"]
import l4_ar as L4
import g10e_flow as F
from dump_probe import rgb

if __name__ == "__main__":
    import l2_ar as L2
    dev = "cuda"
    b, _ = L2.bench(dev)
    clip = L4.Clip(dev, [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]])
    d = pickle.load(open("scratchpad/s64r9D4/dump_train_66400.pkl", "rb"))
    n = len(b["real"])
    for k in range(3):
        ims = [rgb(np.asarray(m), np.asarray(v)) for m, v in zip(d["real"][k * n:(k + 1) * n], d["pv"][k * n:(k + 1) * n])]
        s = b["suite"].cheap(ims)[0]
        print(f"floor set {k}: n {n}, dino_fd32 {s['dino_fd32']:.2f}, clip_fd32 {clip.fd(ims):.2f}, "
              f"struct_auc {F.struct_auc(ims, b['real_f']):.3f}, stat_gap {s['stat_gap']:.3f}, lone1 {L4.lone1(ims):.4f}", flush=True)

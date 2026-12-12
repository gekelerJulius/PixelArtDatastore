# The scene prior's conditions (owner 2026-11-20: caption -> count + palette + plan), cached beside plan_cache.py's plans.
# Per cached window, rebuilt with the exact crop plan_cache drew (same rng, same canvas calls; checked against the cached
# plan's outside cells and colour count): geo (top, left as shares of the scene, scene h, w over 512), the palette slots it
# uses and their Oklab, and the window's own SigLIP2 vector (the ceiling arm and the follow yardstick, never a deploy input):
# a whole scene's stored vector, else the vision tower on the crop, for the first VEC_N crops of a set only (~80 a second).
# Per scene row, once: every caption segment of pad.gen.captions' parts encoded by SigLIP2's text tower, so a trainer
# composes captions on the CPU as Text.enc pools them (normalised sum of segment vectors). A row with no parts gets the
# noun head's tags off its stored vector as its caption, as l4_parts2 did. Card: ./gpu-job.sh cond scratchpad/cond_cache.sh
import glob, os, pickle, re, sys, time
import numpy as np
import torch

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import l4_ar as L4, g10e_flow as F
from mdm import OUTT, PK, G
from links_mdm3 import ncol
from pad.gen.colour import from_oklab

DEV = os.environ.get("DEV", "cuda")
SETS = os.environ.get("SETS", "scratchpad/plan_prior/cache:0,scratchpad/plan_prior/cache_b:1,scratchpad/plan_prior/cache_c:2,"
                      "scratchpad/plan_prior/cache_v2:3")  # dir:SEED as plan_cache ran it (queue_plan1.sh, queue_plan2.sh)
VEC_N, LIMIT = int(os.environ.get("VEC_N", "64000")), int(os.environ.get("LIMIT", "0"))  # LIMIT: parts per set (a smoke test)
CAPS = os.environ.get("CAPS", "scratchpad/plan_prior/caps")
SEG_KEYS = ("title", "view", "desc", "tags", "author", "style")


def windows(maps, PV, SIG, sig_model):
    for spec in SETS.split(","):
        d, seed = spec.rsplit(":", 1)
        out, crops = f"{d}_cond", 0
        os.makedirs(out, exist_ok=True)
        for f in sorted(glob.glob(f"{d}/part_*.npz"))[:LIMIT or None]:
            p = int(re.search(r"part_(\d+)", f)[1])
            path = f"{out}/part_{p:04d}.npz"
            if os.path.exists(path):
                crops += int(np.load(path)["crop"].sum())
                continue
            z, t0 = np.load(f), time.time()
            idx, rng = z["idx"], np.random.default_rng(p + 1000003 * int(seed))
            geo, used, vec, crop = [], [], [], []
            for i in range(0, len(idx), 16):  # plan_cache's chunks, so its rng draws repeat exactly
                ix = idx[i:i + 16]
                tk, ins, g, _ = L4.canvas([maps[j] for j in ix], rng, True)
                tk, ins = torch.from_numpy(tk), torch.from_numpy(ins)
                pl = torch.from_numpy(z["plan"][i:i + 16].astype(np.int64))
                assert ((torch.nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5) == (pl != PK)).all(), f"{f}: crop differs"
                m = torch.where(ins, tk, OUTT)
                assert (ncol(m).numpy() == z["cnt"][i:i + 16]).all(), f"{f}: colour count differs"
                u = torch.zeros(len(m), OUTT + 1, dtype=torch.bool).scatter_(1, m.flatten(1), True)[:, :OUTT]
                v = SIG[ix].astype(np.float32)
                fit = (np.maximum(*maps.ix[ix, 2:4].T) <= G) & (np.abs(v).sum(1) > 0)
                run = ~fit & (crops + np.cumsum(~fit) <= VEC_N)
                v[~fit] = 0
                if run.any() and sig_model is not None:
                    from pad.gen.siglip import Sig
                    lab = PV[ix][..., 1:].float()[torch.arange(len(ix))[:, None, None], tk.clamp(max=OUTT - 1)]
                    xs = []
                    for k in np.flatnonzero(run):  # the window cut to its scene's box, as l4_ar's nouns_of did
                        r_, c_ = ins[k].any(1).nonzero()[:, 0], ins[k].any(0).nonzero()[:, 0]
                        xs.append(Sig.prep(from_oklab(lab[k][r_[0]:r_[-1] + 1, c_[0]:c_[-1] + 1])))
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
                        o = sig_model(pixel_values=torch.cat(xs).to(DEV, torch.bfloat16)).pooler_output.float()
                    v[run] = torch.nn.functional.normalize(o, dim=-1).cpu().numpy()
                crops += int(run.sum())
                geo.append(g); used.append(u.numpy()); vec.append(v); crop.append(run)
            np.savez(path + ".tmp.npz", idx=idx, geo=np.concatenate(geo).astype(np.float16), used=np.concatenate(used),
                     vec=np.concatenate(vec).astype(np.float16), crop=np.concatenate(crop),
                     has_vec=np.abs(np.concatenate(vec)).sum(1) > 0)
            os.replace(path + ".tmp.npz", path)
            print(f"{path}: {len(idx)} windows, {int(np.concatenate(crop).sum())} crops through the vision tower, "
                  f"{time.time() - t0:.0f} s", flush=True)


def captions(rows, ids, PARTS, SIG):
    """-> vecs (U, 1152) fp16 unit vectors of the distinct segments, seg (S,) index into vecs, part (S,) index into SEG_KEYS,
    off (R + 1,): row j's segments are seg[off[j]:off[j + 1]]"""
    from pad import nouns
    texts, part, off = [], [], [0]
    tagged = 0
    for r in rows:
        p = PARTS[r] if r < len(PARTS) else None
        if p is None or not any(p.get(k) for k in SEG_KEYS[:5]):  # no caption: the noun head off the stored vector
            v = SIG[r].astype(np.float32)
            t = nouns.tags(v[None] / max(np.linalg.norm(v), 1e-6))[0] if np.abs(v).sum() else []
            p, tagged = {"tags": f"It shows {', '.join(t)}." if t else "pixel art"}, tagged + 1
        for k, key in enumerate(SEG_KEYS):
            for s in ((p.get(key) or "").split("\n\n") if key == "view" else [p.get(key) or ""]):
                if s.strip():
                    texts.append(s); part.append(k)
        off.append(len(texts))
    uniq = {t: i for i, t in enumerate(dict.fromkeys(texts))}
    print(f"captions: {len(rows)} rows, {len(texts)} segments, {len(uniq)} distinct, {tagged} rows tagged off the vector",
          flush=True)
    src = f"{F.SRC}/tcache"  # v1's segment vectors (g10e_flow.cache); only its pooled ones are read, not the 32 GB of word states
    key = {t: i for i, t in enumerate(pickle.load(open(f"{src}/keys.pkl", "rb")))}
    pooled = np.load(f"{src}/pooled.npy", mmap_mode="r")
    vecs, todo = np.zeros((len(uniq), 1152), np.float16), []
    for t, i in uniq.items():
        if t in key:
            vecs[i] = pooled[key[t]]
        else:
            todo.append((t, i))
    print(f"  {len(uniq) - len(todo)} segments from the text cache, {len(todo)} through the tower", flush=True)
    T, t0 = F.Text(DEV), time.time()
    for i in range(0, len(todo), 256):
        ch = todo[i:i + 256]
        with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
            v, _ = T(T.tok([t for t, _ in ch], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"])
        vecs[[j for _, j in ch]] = v.cpu().numpy()
        if i % (256 * 400) == 0:
            print(f"  {i + len(ch)} / {len(todo)} segments, {time.time() - t0:.0f} s", flush=True)
    return vecs, np.array([uniq[t] for t in texts], np.int64), np.array(part, np.int8), np.array(off, np.int64)


def main():
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load("cpu")
    SIG = np.load(f"{L4.DATA2}/sig.npy", mmap_mode="r")
    sig_model = None
    if DEV == "cuda" or os.environ.get("CPU_VEC"):
        from pad.gen.siglip import Sig
        sig_model = Sig(DEV).m
    windows(maps, PV, SIG, sig_model)
    rows = np.unique(np.concatenate([np.load(f)["idx"] for spec in SETS.split(",")
                                     for f in sorted(glob.glob(f"{spec.rsplit(':', 1)[0]}/part_*.npz"))[:LIMIT or None]]))
    if os.path.exists(f"{CAPS}.npz"):
        return
    rows = rows[:int(os.environ.get("CAP_N", "0")) or None]  # CAP_N: a smoke test's rows
    vecs, seg, part, off = captions(rows, ids, PARTS, SIG)
    np.savez(f"{CAPS}.tmp.npz", rows=rows, vecs=vecs, seg=seg, part=part, off=off)
    os.replace(f"{CAPS}.tmp.npz", f"{CAPS}.npz")
    print(f"{CAPS}.npz written", flush=True)


if __name__ == "__main__":
    main()

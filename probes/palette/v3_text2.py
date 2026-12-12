"""v3's caption segments for one3_pyr8 (owner 2026-12-12): text.npz plus the florence2 descriptions agrees_any rejected
and a weight a segment, -> scratchpad/v3/text2.npz (img, seg, part, off, w) and text2_vecs.npy (text_vecs.npy's rows,
then the new descriptions'), noun_idf.npy (vocab,) for the windows' own tags.

  rejected descriptions: v3_f2_reject.py, held whole rows: text -> image top1 0.303 -> 0.547 with one at weight 1
      (kept ones 0.447 -> 0.825), so they carry more about their image than they get wrong; part 2 (desc) as the kept.
  w: a tags segment's noun's idf, log(images with tags / images with the noun), every other segment 1; a part's vector
      is its segments' w-weighted mean (v3_cap_mix.py: tags top1 0.121 -> 0.204, the full mix 0.432 -> 0.468).

    ./gpu-job.sh v3-text2 env PYTHONPATH=. .venv/bin/python probes/palette/v3_text2.py
"""
import os
import time

import numpy as np

R = "scratchpad/v3"


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    from pad import db
    from pad.gen.siglip import REPO
    t0 = time.time()
    z = np.load(f"{R}/text.npz")
    img, seg, part, off = z["img"], z["seg"], z["part"], z["off"]
    vecs = np.load(f"{R}/text_vecs.npy", mmap_mode="r")
    nv = np.load(f"{R}/noun_vecs.npy").astype(np.float32)
    D, U = len(vecs), len(img)
    u_of = np.repeat(np.arange(U), np.diff(off))  # each segment's image
    has_d = np.zeros(U, bool)
    has_d[u_of[part == 2]] = True

    # idf of each tags noun over the images that have tags
    tg = part == 3
    ut = np.unique(seg[tg])
    noun_of = dict(zip(ut, (np.asarray(vecs[ut], np.float32) @ nv.T).argmax(1)))
    tn = np.array([noun_of[s] for s in seg[tg]])
    df = np.bincount(np.unique(u_of[tg] * len(nv) + tn) % len(nv), minlength=len(nv))  # an image counts a noun once
    n_tag = len(np.unique(u_of[tg]))
    idf = np.log(n_tag / np.maximum(df, 1)).astype(np.float32)
    w = np.ones(len(seg), np.float32)
    w[tg] = idf[tn]
    np.save(f"{R}/noun_idf.npy", idf)
    print(f"idf: {n_tag} images with tags, {len(ut)} tag nouns; idf p10/50/90 "
          f"{np.percentile(idf[tn], [10, 50, 90]).round(2)}, {time.time() - t0:.0f} s", flush=True)

    # florence2 where the description was left out
    conn, rej = db.connect(), {}
    for c in range(0, U, 50_000):
        u = [int(i) for i in img[c:c + 50_000]]
        for i, t in conn.execute("SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id = ANY(?)",
                                 (u,)).fetchall():
            rej[i] = t
    conn.close()
    pos = {int(i): j for j, i in enumerate(img)}
    new = sorted((pos[i], " ".join(t.split())) for i, t in rej.items() if t and t.strip() and not has_d[pos[i]])
    print(f"florence2 on {len(rej)} of {U} images ({len(rej) / U:.3f}); kept as desc {has_d.mean():.3f}, "
          f"rejected {len(new)} ({len(new) / U:.3f}), {time.time() - t0:.0f} s", flush=True)

    cache = f"{R}/text2_new.npy"  # the encoded descriptions, so a failure after the tower costs no rerun of it
    if os.path.exists(cache) and len(np.load(cache, mmap_mode="r")) == len(new):
        nvec = np.load(cache)
    else:
        m = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).text_model.to("cuda").eval().requires_grad_(False)
        tok, B = AutoTokenizer.from_pretrained(REPO), 512
        nvec = np.zeros((len(new), vecs.shape[1]), np.float16)
        for c in range(0, len(new), B):
            x = tok([t for _, t in new[c:c + B]], padding="max_length", max_length=64, truncation=True,
                    return_tensors="pt")
            with torch.no_grad():
                nvec[c:c + B] = F.normalize(m(input_ids=x["input_ids"].cuda()).pooler_output.float(),
                                            dim=-1).cpu().numpy()
        np.save(cache, nvec)
    print(f"encoded {len(new)} descriptions, {time.time() - t0:.0f} s", flush=True)

    out = np.lib.format.open_memmap(f"{R}/text2_vecs.npy", "w+", np.float16, (D + len(new), vecs.shape[1]))
    for c in range(0, D, 1 << 20):
        out[c:min(c + (1 << 20), D)] = vecs[c:c + (1 << 20)]
    out[D:] = nvec
    out.flush()
    # the new segments slot in with their image (stable order: the old segments first, the description after)
    nu = np.array([u for u, _ in new], np.int64)
    au = np.concatenate([u_of, nu])
    o = np.argsort(au, kind="stable")
    seg2 = np.concatenate([seg, D + np.arange(len(new))])[o]
    part2 = np.concatenate([part, np.full(len(new), 2, np.int8)])[o]
    w2 = np.concatenate([w, np.ones(len(new), np.float32)])[o].astype(np.float16)
    off2 = np.concatenate([[0], np.cumsum(np.bincount(au, minlength=U))]).astype(np.int64)
    np.savez(f"{R}/text2.npz", img=img, seg=seg2, part=part2, off=off2, w=w2)
    print(f"v3 text2 done: {len(seg2)} segments, desc on {(np.bincount(np.repeat(np.arange(U), np.diff(off2))[part2 == 2], minlength=U) > 0).mean():.3f} "
          f"of images, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

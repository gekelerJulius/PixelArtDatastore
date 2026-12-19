"""What the store already knows about v3's source images, joined onto data v3 by id (part 37, "What the store adds").

  --prep (CPU + store)  per source image: its caption segments (qwen3-vl title and view paragraphs, florence2 where
                        another source vouches for it, the author's title), the noun head's tags off its stored SigLIP2
                        vector (every image with a vector; the tags segment is one "It shows <noun>." per noun),
                        reject_p, the taste head's score (pref_curve's `value`: one_data read `conf` of any source, and
                        the gate decks' rows carry a deal order of 7-10 there, § evals.TASTE), and a copy/variant/sheet
                        group representative -> scratchpad/v3/side_prep.pkl
  (default, the card)   every distinct segment through SigLIP2's text tower (64 tokens, max_length padding, as
                        pad.gen.siglip.Text) -> scratchpad/v3/text_vecs.npy (D, 1152) fp16 unit; text.npz: img (U,) image ids,
                        seg (S,) into vecs, part (S,) into PARTS, off (U + 1,): image u's segments are
                        seg[off[u]:off[u + 1]]; side.npz: row_img (n,) row -> u, rej (U,), held2 (n,) held by group

A trainer composes a caption per visit as cond_cache's consumers do: each part kept at its rate, a part's segments
averaged, the parts summed and normalised. That is the deploy input (a prompt through the text tower), where the
image vector plus LAFITE noise is only a stand-in for it.
  python probes/palette/v3_side.py --prep [--limit N];  ./gpu-job.sh v3-text python probes/palette/v3_side.py"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path[:0] = [".", "probes/palette"]
OUT = os.environ.get("OUT", "scratchpad/v3")
PARTS = ("title", "view", "desc", "tags", "author")
DEV = os.environ.get("DEV", "cuda")
TCACHE = "scratchpad/g10e/tcache"  # g10e_flow's pooled segment vectors, reused where a text matches


def prep(limit):
    from one_data import held

    from pad import db, nouns
    from pad.gen import caption_match as cm
    ids = np.load(f"{OUT}/ids.npy")
    U, first, row_img = np.unique(ids, return_index=True, return_inverse=True)
    sig, has = np.load(f"{OUT}/sig.npy", mmap_mode="r"), np.load(f"{OUT}/has_sig.npy")
    if limit:
        U, first = U[:limit], first[:limit]
    vocab = set(nouns.head()["vocab"].tolist())
    TAG = {w: f"It shows {w}." for w in vocab}  # one string a noun, not one an image: 5.3M images x up to 12 tags
    conn, t0 = db.connect(), time.time()
    texts, rej, rep, CH = [], np.full(len(U), np.nan, np.float32), U.copy(), 50_000
    taste = np.full(len(U), np.nan, np.float32)
    for c in range(0, len(U), CH):
        u = [int(i) for i in U[c:c + CH]]
        def q(sql, u=u):
            return dict(conn.execute(sql, (u,)).fetchall())
        qw = q("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl' AND image_id = ANY(?)")
        f2 = q("SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id = ANY(?)")
        au = q("SELECT image_id, meta->>'title' FROM image_side WHERE image_id = ANY(?)")
        rj = q("SELECT id, reject_p FROM images WHERE id = ANY(?)")
        tq = q("SELECT image_id, value::float8 FROM image_facts WHERE attr = 'pref_pred' AND source = 'pref_curve' "
               "AND image_id = ANY(?)")
        gr = q("SELECT m.image_id, min(g.rep) FROM membership m JOIN groups g ON g.id = m.group_id "
               "WHERE g.kind IN ('copy', 'variant', 'sheet') AND m.image_id = ANY(?) GROUP BY 1")
        fr = first[c:c + CH]
        X = sig[fr].astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
        tags = cm.ranked_tags(X)
        for j, i in enumerate(u):
            ps = (qw.get(i) or "").strip().split("\n\n")
            title, a, d = ps[0].strip(), (au.get(i) or "").strip(), f2.get(i)
            tg = tags[j] if has[fr[j]] else []
            p = {"title": [title] if title else [], "view": [s.strip() for s in ps[1:] if s.strip()],
                 "desc": [" ".join(d.split())] if d and cm.agrees_any(d, (title, a), tg, vocab) else [],
                 "tags": [TAG[w] for w in tg], "author": [f'Title: "{a}"'] if len(a) > 2 else []}
            texts.append(p)
            rej[c + j] = np.nan if rj.get(i) is None else rj[i]
            taste[c + j] = np.nan if tq.get(i) is None else tq[i]
            rep[c + j] = min(i, gr.get(i) or i)
        print(f"  {c + len(u)}/{len(U)} images, {time.time() - t0:.0f} s", flush=True)
    conn.close()
    cov = {k: np.mean([bool(p[k]) for p in texts]) for k in PARTS}
    print("prep: " + ", ".join(f"{k} {v:.3f}" for k, v in cov.items()) +
          f"; none {np.mean([not any(p.values()) for p in texts]):.3f}; reject_p >= 0.5 {np.mean(rej >= 0.5):.3f}; "
          f"in a group {np.mean(rep != U):.3f}; taste >= 4 {np.mean(taste >= 4):.4f}, none {np.isnan(taste).mean():.3f}",
          flush=True)
    hv = np.array([held(int(r)) for r in rep])
    with open(f"{OUT}/side_prep.pkl", "wb") as f:
        pickle.dump({"U": U, "texts": texts, "rej": rej, "taste": taste, "row_img": row_img if not limit else None,
                     "held2": hv[row_img] if not limit else None}, f)


def encode():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    from pad.gen.siglip import REPO
    with open(f"{OUT}/side_prep.pkl", "rb") as f:
        P = pickle.load(f)
    seg_t, part, off = [], [], [0]
    for p in P["texts"]:
        for k, key in enumerate(PARTS):
            seg_t += p[key]
            part += [k] * len(p[key])
        off.append(len(seg_t))
    uniq = {t: i for i, t in enumerate(dict.fromkeys(seg_t))}
    vecs, todo = np.zeros((len(uniq), 1152), np.float16), []
    key = {}
    if os.path.exists(TCACHE):
        with open(f"{TCACHE}/keys.pkl", "rb") as f:
            key = {t: i for i, t in enumerate(pickle.load(f))}
    pooled = np.load(f"{TCACHE}/pooled.npy", mmap_mode="r") if key else None
    for t, i in uniq.items():
        if t in key:
            vecs[i] = pooled[key[t]]
        else:
            todo.append((t, i))
    print(f"encode: {len(P['U'])} images, {len(seg_t)} segments, {len(uniq)} distinct, {len(uniq) - len(todo)} from "
          f"the text cache, {len(todo)} through the tower", flush=True)
    m = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).text_model.to(DEV).eval().requires_grad_(False)
    tok, t0, B = AutoTokenizer.from_pretrained(REPO), time.time(), 1024
    for c in range(0, len(todo), B):
        ch = todo[c:c + B]
        x = tok([t for t, _ in ch], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.no_grad():
            v = F.normalize(m(input_ids=x["input_ids"].to(DEV)).pooler_output.float(), dim=-1)
        vecs[[j for _, j in ch]] = v.cpu().numpy()
        if c % (B * 500) == 0:
            print(f"  {c + len(ch)}/{len(todo)} segments, {(c + len(ch)) / (time.time() - t0):.0f}/s", flush=True)
    np.save(f"{OUT}/text_vecs.npy", vecs)
    np.savez(f"{OUT}/text.npz", img=P["U"], seg=np.array([uniq[t] for t in seg_t], np.int64),
             part=np.array(part, np.int8), off=np.array(off, np.int64))
    np.savez(f"{OUT}/side.npz", row_img=P["row_img"], rej=P["rej"], held2=P["held2"], taste=P["taste"])
    print(f"v3 text done: {len(todo) / (time.time() - t0):.0f} segments/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="prep only the first N images (a timing sample; writes no row maps)")
    a = ap.parse_args()
    prep(a.limit) if a.prep else encode()

"""R1 (TODO 176): Iris drawing from up to 8 reference images in context.
(2026-10-29, docs/generation/multiref-and-tokens.md § R1)

References enter as clean patch tokens through Iris's own patch embedder, appended to the image stream after the
target's. rope_2d's frame axis tells them apart: FRAME_PAIRS of the slowest xy pairs, which turn < 1e-2 rad across
a whole image at theta 1e4 / scale 16 (rope_2d's docstring), carry frame 0 for the target and 1..k for the
references, so the target's geometry is the deployed model's. Only the target's tokens reach the pixel blocks:
references are read, never predicted (the library's _fetch_rope_pix reserves exactly this).

R0 (probes/multiref.py) is why: a retrieved set carries +0.073 cos more of the target than PLAN's one pick, and its
average goes typical rather than off-manifold. So the set is combined by the model and never in embedding space,
and training targets are always real images.
"""
import os

import numpy as np

FRAME_PAIRS = 2
REF_TOKENS = int(os.environ.get("REF_TOKENS", "1024"))
LEAK = 0.9  # plan_prompts' line: a neighbour this close is a copy, and copies teach copying
THRESH = float(os.environ.get("REF_THRESH", "0.143"))  # R0: the p10 text score a prompt's own target gets


def fit(a, n, K, rng=None, p=16):
    """A native (h, w, 3) reference as pixels for one of n slots of REF_TOKENS: at the trainer's K-fold scale if it
    fits, else at native scale, else a native-scale crop (random with rng, centred without). Never a resample:
    every-d-th-pixel NEAREST turns a checkerboard dither flat, and the palette, clusters and dither are what a
    pixel reference is for (M3: Iris's rendering is the tell, and content PLAN's text already carries)."""
    per = REF_TOKENS // max(n, 1)
    s = K if (a.shape[0] * K // p) * (a.shape[1] * K // p) <= per else 1
    h, w = a.shape[0] * s // p, a.shape[1] * s // p
    f = min(1.0, (per / max(h * w, 1)) ** 0.5)
    ph, pw = max(1, int(h * f)) * p // s, max(1, int(w * f)) * p // s
    y0, x0 = ((rng.integers(a.shape[0] - ph + 1), rng.integers(a.shape[1] - pw + 1)) if rng is not None
              else ((a.shape[0] - ph) // 2, (a.shape[1] - pw) // 2))
    return a[y0:y0 + ph, x0:x0 + pw].repeat(s, 0).repeat(s, 1)


def forward(model, x, t, y, y_mask, refs=()):
    """IrisDiT.forward (iris3b/models/dit.py) with refs, a list of (3, h, w) tensors shared by the batch, appended to
    the image stream. Kept in the library's order so a diff against it is the whole change; no capture, and the
    pixel-block head only, which is Iris-3B's."""
    import torch
    import torch.nn.functional as F
    from iris3b.nn.rope import rope_2d
    cfg, p = model.cfg, model.cfg.patch_size
    batch, _, height, width = x.shape
    grid = (height // p, width // p)
    n_patches = grid[0] * grid[1]
    s = model.s_embedder(F.unfold(x, kernel_size=p, stride=p).transpose(1, 2))
    grids = [grid]
    for r in refs:
        grids.append((r.shape[1] // p, r.shape[2] // p))
        tok = model.s_embedder(F.unfold(r[None].to(x.dtype), kernel_size=p, stride=p).transpose(1, 2))
        s = torch.cat([s, tok.expand(batch, -1, -1)], 1)
    t_emb = model.t_embedder(t)
    cond = F.silu(t_emb)
    y = model.y_embedder(y[:, :cfg.text_len], y_mask[:, :cfg.text_len])
    if model.y_pos_embedding is not None:
        y = y + model.y_pos_embedding[:, :y.shape[1]].to(y.dtype)
    head_dim = cfg.hidden_size // cfg.num_heads
    rope_img = torch.cat([rope_2d(head_dim, h, w, theta=cfg.rope_theta, scale=cfg.rope_scale, aspect=cfg.rope_aspect,
                                  frame_pairs=FRAME_PAIRS, frame_theta=cfg.rope_frame_theta, frame_index=j)
                          for j, (h, w) in enumerate(grids)]).to(x.device)
    rope_txt = model._fetch_rope_txt(y.shape[1], x.device)
    from iris3b.models import ac
    policy = model.activation_checkpointing if model.training else "none"
    for i, block in enumerate(model.blocks):
        s, y = ac.run(block, (s, y, cond, rope_img, rope_txt), policy, i, model.ac_selective_every)
    s = F.silu(t_emb + s[:, :n_patches])
    s_cond = s.reshape(batch * n_patches, -1)
    pixels = model.pixel_embedder(x)
    rope_pix = model._fetch_rope_pix(grid, x.device)
    for i, block in enumerate(model.pixel_blocks):
        pixels = ac.run(block, (pixels, s_cond, rope_pix, grid), policy, i, model.ac_selective_every)
    out = model.final_layer(pixels)
    folded = out.reshape(batch, n_patches, p * p, -1).permute(0, 3, 2, 1).reshape(batch, -1, n_patches)
    return F.fold(folded, output_size=(height, width), kernel_size=p, stride=p)


def _banned(conn, ids):
    """id -> the ids dupe_edges ties it to."""
    out = {}
    for a, b in conn.execute("SELECT a_id, b_id FROM dupe_edges WHERE a_id = ANY(?) OR b_id = ANY(?)",
                             (list(ids), list(ids))).fetchall():
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def knn(queries, pool, n=16):
    """query id -> up to n pool ids nearest by SigLIP2 image cos, copies excluded: itself, its dupe_edges and
    anything at cos >= LEAK. A training image's references, so the training set's neighbours by construction."""
    import torch

    from pad import db, dupes
    conn = db.connect()
    every = sorted(set(queries) | set(pool))
    ids, V = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, every))})")
    V = torch.nn.functional.normalize(V.float(), dim=1)
    at = {i: j for j, i in enumerate(ids)}
    pj = [at[i] for i in pool if i in at]
    qs = [i for i in queries if i in at]
    val, col = dupes.topk_sim(V[pj], None, 4 * n, q=V[[at[i] for i in qs]])
    ban = _banned(conn, every)
    conn.close()
    out = {}
    for i, vs, cs in zip(qs, val, col):
        keep = [ids[pj[c]] for v, c in zip(vs, cs) if v < LEAK and ids[pj[c]] != i and ids[pj[c]] not in ban.get(i, ())]
        out[i] = keep[:n]
    print(f"refs knn: {len(out)}/{len(queries)} queries, {np.mean([len(v) for v in out.values()]):.1f} kept of {n}",
          flush=True)
    return out


def text_sets(ids, heads, pool, n=8, chunk=1024):
    """Training row id -> up to n pool ids its own caption head retrieves: `retrieve()`'s search run for every
    training row (R2). R1 trained on `knn()`'s image neighbours, closer to the target than anything text retrieval
    finds at sampling, and its references cost 0.067 SigLIP at the bench. Same bans as `retrieve()`: the row itself,
    its dupe_edges and anything at cos >= LEAK to it. Batched, since one matvec per row is ~17 min over 50k rows."""
    import torch

    from pad import db, dupes, embed
    conn = db.connect()
    every = sorted(set(ids) | set(pool))
    vid, V = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, every))})")
    V = torch.nn.functional.normalize(V.float(), dim=1)
    at = {i: j for j, i in enumerate(vid)}
    pj = torch.tensor([at[i] for i in pool if i in at])
    P, pids = V[pj], [vid[j] for j in pj.tolist()]
    ban = _banned(conn, every)
    conn.close()
    keep = [(i, h) for i, h in zip(ids, heads) if i in at]
    out = {}
    for s in range(0, len(keep), chunk):
        part = keep[s:s + chunk]
        Q = torch.nn.functional.normalize(torch.from_numpy(embed.query_text([h for _, h in part], "pixel_nouns")).float(), dim=1)
        S = (Q @ P.T).masked_fill(V[[at[i] for i, _ in part]] @ P.T >= LEAK, -9)  # the >= LEAK mask also takes the row itself
        val, col = S.topk(n + 8, dim=1)
        for (i, _), vs, cs in zip(part, val.tolist(), col.tolist()):
            b = ban.get(i, ())
            out[i] = [pids[c] for v, c in zip(vs, cs) if v >= THRESH and pids[c] not in b][:n]
        print(f"refs text_sets: {s + len(part)}/{len(keep)}", flush=True)
    # query_text leaves the whole SigLIP2 resident on the card: R2's first run trained ~400 MB above R1, skipped 148
    # steps on OOM and died at step 2,047 with nothing saved
    embed.free_vram()
    print(f"refs text_sets: {np.mean([len(v) for v in out.values()]):.2f} of {n} kept per row at {THRESH}", flush=True)
    return out


def retrieve(heads, targets, pool, k=8):
    """R0's search for the bench: per prompt head, the pool ids whose SigLIP2 image vector the pixel_nouns text
    tower scores >= THRESH, best first, at most k. The bench's targets, their dupe_edges and anything at cos >= LEAK
    to the target are out, the same ban PLAN's picks carry."""
    import torch

    from pad import db, dupes, embed
    conn = db.connect()
    ban = set(targets)
    for v in _banned(conn, targets).values():
        ban |= v
    pool = sorted(set(pool) - ban)
    ids, V = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, pool))})")
    V = torch.nn.functional.normalize(V.float(), dim=1)
    T = dict(zip(*dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, targets))})")))
    conn.close()
    Q = torch.nn.functional.normalize(torch.from_numpy(embed.query_text(heads, "pixel_nouns")).float(), dim=1)
    out = []
    for q, tid in zip(Q, targets):
        s = V @ q
        if tid in T:
            s = s.masked_fill(V @ torch.nn.functional.normalize(T[tid].float(), dim=0) >= LEAK, -9)
        top = s.topk(k)
        out.append([ids[j] for v, j in zip(top.values.tolist(), top.indices.tolist()) if v >= THRESH])
    print(f"refs retrieve: {np.mean([len(o) for o in out]):.2f} of {k} kept per prompt at {THRESH}", flush=True)
    return out

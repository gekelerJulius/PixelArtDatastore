# L4 (2026-11-14, owner: "start with this 4-pix layout model as soon as possible ... architectures that should
# definitely work"): the 4 px layout drawn one block at a time by a causal transformer, then G10l (trained on the
# real 4 px map, suite FD32 18.6 on it) draws 2 px on it and G9 the last hop.
# Why (coarse-to-fine.md, "Step back after G10t"): every failure since G2 committed many dependent cells in one step
# from per-cell marginals - speckle drawn independently, no strokes drawn confident-first - and every success had its
# ambiguous decisions fixed by its input or made one at a time. An AR model's CE is the joint's exact likelihood, so
# the loss is the right one, and G7 (AR, whole scenes) already drew real layouts. Full causal attention, not G5's
# 15 px conv window, which is what garbled G5's objects. Recipe as Parti / LlamaGen: decoder-only, cross-attention to
# the text, 10% condition drop so classifier-free guidance can be added (not used yet).
# A token is a 4 px block's commonest 2 px a-slot over its inside cells, ties to the lower slot: exactly g10e_flow's
# coarse() at CPX=4 without CTIE, which is what G10l read. The output points at the scene's palette entries (G10e's
# pointer head: a slot is a different colour in every scene).
# REPA=1 (owner, 2026-11-14: "learning semantics and objects and caption following is exactly the hard part"): L4's
# drawn layouts carried no objects (l2 sheet5) while the caption explained 1.4% of its held-out CE. Two alignment
# losses on block REPA_AT's tokens, REPA's (Yu et al. 2024) 3-layer MLP and -cos, weight 0.5 each: every 4x4 group of
# blocks to DINOv3-B/16's patch feature of the same 16 px (G10's target: a 256 canvas is its 16x16 grid exactly), and
# the inside blocks' mean to the scene's stored SigLIP2 vector, which is trained to sit near its caption's. Targets are
# reals only, teacher-forced, so nothing here sees a draw and neither encoder can be gamed. The suite's DINO is
# v2-S, and the judge neither loss reads is CLIP B/32 (clip_fd32), which picks best.pt. The heads live outside the
# net, so a pre-REPA checkpoint resumes with its optimiser.
# Evals draw L4 -> L2 (L2CK, T 0.85) -> G9, the chain this layout is for; G10l is retired.
#   l4_ar.py train | check        (env: g10e_flow's and l2_ar's flags, CPX=4; L2CK, CFG, TEMP)
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g10e_flow as F
import g9_tree as N
import tok as T

OUT = os.environ.get("L4_OUT", "scratchpad/l4")
D, DEPTH, H = int(os.environ.get("D", "384")), int(os.environ.get("DEPTH", "12")), 6
BATCH, TRAIN_S, SAVE_S = int(os.environ.get("BATCH", "16")), float(os.environ.get("TRAIN_S", "86400")), 1800
G4 = F.L // 2  # 64x64 blocks a 256 px window
OUTT = T.NT  # the token of a block with no inside cell: never predicted, forced when drawing
CKPT = os.environ.get("CKPT", "1") == "1"  # activation checkpointing: 16 x 4096 tokens x 12 blocks, untested on the card yet
TEMP, CFG = float(os.environ.get("TEMP", "1.0")), float(os.environ.get("CFG", "1.0"))
EMA = 0.9995
REPA, REPA_AT, LAM = os.environ.get("REPA", "1") == "1", DEPTH // 3, 0.5  # REPA: a third of the way up (SiT-XL's 8 of 28)
# CLU=1 (todo/200, owner 2026-11-14: condition on a centroid, sample from that cluster): the draws covered 3/8 of the
# bench reals' 64 SigLIP2 clusters at half their spread (coarse-to-fine.md, "Variety of the chain's draws"), and
# heat lowered both. A zero-initialised embedding of the scene's cluster joins the per-sample bias, dropped 10% to
# index NC so the unconditional path stays trained; drawn from a real's cluster, coverage is by construction and the
# spread inside a cluster is what is left to measure. Training reads the stored full-scene vector's cluster, the bench
# the crop's (the suite's own SigLIP2 of the real), which is what sig_clusters reads.
CLU, NC = os.environ.get("CLU") == "1", 64
# todo/199: l4_data2.py's 2.55M scenes in place of data.pkl's 146k. v1's rows come first and keep their captions and
# their held-out split; the rest have no parts here, so they train caption-dropped (keep 0) as half of every batch
# CLU_ALL: the code also as a zero-initialised bias at every block's input, as DiT conditions every block (adaLN)
# rather than the tokens once - CLU's first hour moved sig_clusters 0.35 -> 0.40 and sig_hit not at all
CLU_ALL = CLU and os.environ.get("CLU_ALL") == "1"
# SIGC (review 2026-11-14, owner: build): the scene's stored SigLIP2 vector as a zero-initialised bias beside the
# caption. Neither stage read its caption (shuffling it cost L4 1.3-1.5% of loss) and 94% of data v2 has none, so the
# draws fell to the commonest scenes; every row has a vector. Dropped 10% to zeros for an unconditional path. A draw
# takes a real's vector (the bench: its real crop's, through the suite's SigLIP2), as IC-GAN conditions on instances.
SIGC = os.environ.get("SIGC") == "1"
DATA2 = os.environ.get("DATA2")  # its directory
EVAL_S = 3600  # an eval draws 128 windows through L2 (6 min); last.pt is every 10 min regardless
CLIP = "openai/clip-vit-base-patch32"
os.makedirs(OUT, exist_ok=True)


def blocks4(two, ins):
    """(b, L, L, 2) two-token map, (b, L, L) inside 2 px cells -> tokens (b, G4, G4) and inside flags (b, G4, G4)"""
    import torch
    F_ = torch.nn.functional
    s = F_.avg_pool2d((F_.one_hot(two[..., 0], T.NT).float() * ins[..., None]).permute(0, 3, 1, 2), 2)
    fl = s.sum(1) > 0
    return torch.where(fl, s.argmax(1), OUTT), fl


def coarse_of(tok, fl, pv):
    """drawn 4 px tokens -> G10l's coarse input (b, 4, L, L), as F.coarse builds it from a real map"""
    import torch
    bi = torch.arange(len(tok), device=tok.device)[:, None, None]
    col = F.lab(pv)[bi, tok.clamp(max=T.NT - 1)].permute(0, 3, 1, 2) * fl[:, None]
    co = torch.cat([col, fl[:, None].float() * 2 - 1], 1)
    return co.repeat_interleave(2, 2).repeat_interleave(2, 3)


def block_cls(D, H):
    """the decoder block, shared with l2_ar: causal self-attention (KV-cached when drawing), cross-attention, MLP"""
    import torch
    from torch import nn
    hd = lambda u: u.unflatten(-1, (H, D // H)).transpose(1, 2)

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.n1, s.n2, s.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
            s.qkv, s.o1, s.q, s.kv, s.o2 = nn.Linear(D, 3 * D), nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D)
            s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(approximate="tanh"), nn.Linear(4 * D, D))

        def mem(s, m):
            return [hd(u) for u in s.kv(m).chunk(2, -1)]

        def forward(s, z, mk, mv, att, cache=None, i=None):
            """cache: preallocated (k, v) of the whole sequence; z is then position i alone"""
            F_ = torch.nn.functional
            q, k, v = (hd(u) for u in s.qkv(s.n1(z)).chunk(3, -1))
            if cache is None:
                a = F_.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                cache[0][:, :, i:i + 1], cache[1][:, :, i:i + 1] = k, v
                a = F_.scaled_dot_product_attention(q, cache[0][:, :, :i + 1], cache[1][:, :, :i + 1])
            z = z + s.o1(a.transpose(1, 2).flatten(2))
            z = z + s.o2(F_.scaled_dot_product_attention(hd(s.q(s.n2(z))), mk, mv, attn_mask=att).transpose(1, 2).flatten(2))
            return z + s.mlp(s.n3(z))

    return Block


def net():
    import torch
    from torch import nn
    Block = block_cls(D, H)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pal, self.pid = nn.Linear(4, D), nn.Embedding(T.NT, D)
            self.tin = nn.Linear(D, D)  # a slot's input embedding off its palette entry
            self.spec = nn.Parameter(torch.randn(2, D) * 0.02)  # BOS, OUT
            self.row, self.col = nn.Parameter(torch.randn(G4, D) * 0.02), nn.Parameter(torch.randn(G4, D) * 0.02)
            self.flag = nn.Parameter(torch.randn(2, D) * 0.02)  # is this block inside the scene: known ahead
            self.txt, self.words = nn.Linear(1152, D), nn.Linear(1152, D)
            self.geo = nn.Linear(5 * 16, D)
            self.null = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
            self.norm, self.qo = nn.LayerNorm(D), nn.Linear(D, F.E)
            self.key = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, F.E))
            if CLU:  # last, so every other parameter keeps its place in a pre-CLU optimiser state
                self.clu = nn.Embedding(NC + 1, D)
                nn.init.zeros_(self.clu.weight)
            if CLU_ALL:
                self.clu_b = nn.Embedding(NC + 1, DEPTH * D)
                nn.init.zeros_(self.clu_b.weight)
            if SIGC:
                self.sigc = nn.Linear(1152, D)
                nn.init.zeros_(self.sigc.weight), nn.init.zeros_(self.sigc.bias)

        def prep(self, pooled, words, pv, keep, geo, cl=None, sv=None):
            """-> per-sample bias (b, 1, D), palette entries (b, NT, D), each block's cross k/v, mask, pointer keys"""
            b = len(pv)
            fg = (geo[..., None] * 2 ** torch.arange(8, device=pv.device) * math.pi).flatten(1)
            c = self.txt(pooled.float()) * keep[:, None] + self.geo(torch.cat([fg.sin(), fg.cos()], 1))
            cb = None
            if CLU:
                cl = cl if cl is not None else torch.full((b,), NC, device=pv.device)
                c = c + self.clu(cl)
                cb = self.clu_b(cl).view(b, DEPTH, 1, D) if CLU_ALL else None
            if SIGC:  # None is the dropped vector, so callers that do not know it draw unconditionally
                c = c + self.sigc(sv.float() if sv is not None else pv.new_zeros(b, 1152))
            pe = self.pal(pv) + self.pid.weight
            on = keep[:, None] > 0
            mem = torch.cat([self.null.expand(b, 1, D), self.words(words.to(pe.dtype)), pe], 1)
            att = torch.cat([on.new_ones(b, 1), (words.abs().amax(-1) > 0) & on, (pv[..., 0] > 0.5) & on], 1)[:, None, None]
            return c[:, None], pe, [blk.mem(mem) for blk in self.blocks], att, self.key(pe), pv[..., 0] > 0.5, cb

        def emb(self, prev, pe):
            """previous tokens (b, S) -> input embeddings: BOS for -1, OUT, else the slot's palette entry"""
            bi = torch.arange(len(prev), device=prev.device)[:, None]
            e = self.tin(pe[bi, prev.clamp(0, T.NT - 1)])
            e = torch.where((prev == -1)[..., None], self.spec[0], e)
            return torch.where((prev == OUTT)[..., None], self.spec[1], e)

        def pos(self, fl):
            p = (self.row[:, None] + self.col[None]).flatten(0, 1)  # (S, D) raster order
            return p + self.flag[fl.long()]

        def logits(self, z, keys, on):
            o = torch.einsum("bse,bke->bsk", self.qo(self.norm(z)), keys) / math.sqrt(F.E)
            return o.float().masked_fill(~on[:, None], -1e4)

        def forward(self, tok, fl, pooled, words, pv, keep, geo, rep=False, cl=None, sv=None):
            """teacher-forced: tok, fl (b, G4, G4) -> logits (b, S, NT) for every block (and REP: block REPA_AT's z)"""
            from torch.utils.checkpoint import checkpoint
            c, pe, mkv, att, keys, on, cb = self.prep(pooled, words, pv, keep, geo, cl, sv)
            t = tok.flatten(1)
            prev = torch.cat([t.new_full((len(t), 1), -1), t[:, :-1]], 1)
            z = self.emb(prev, pe) + self.pos(fl.flatten(1)) + c
            zk = None
            for j, (blk, (mk, mv)) in enumerate(zip(self.blocks, mkv)):
                z = z if cb is None else z + cb[:, j]
                z = checkpoint(blk, z, mk, mv, att, use_reentrant=False) if CKPT and self.training else blk(z, mk, mv, att)
                if j + 1 == REPA_AT:
                    zk = z
            return (self.logits(z, keys, on), zk) if rep else self.logits(z, keys, on)

        @torch.no_grad()
        def sample(self, fl, pooled, words, pv, keep, geo, temp=1.0, seed=0, cfg=1.0, cl=None, sv=None):
            """block by block with a KV cache; blocks outside the scene take OUT. cfg != 1 runs the caption-dropped
            half beside it in one batch (the 10% drop in training is what makes it defined) and draws from
            u + cfg * (c - u), as LlamaGen does"""
            b, S = len(pv), G4 * G4
            g = torch.Generator(pv.device).manual_seed(seed)
            if cfg != 1.0:
                fl, pooled, words, pv, geo = (torch.cat([v, v]) for v in (fl, pooled, words, pv, geo))
                keep = torch.cat([keep, torch.zeros_like(keep)])
                cl = None if cl is None else torch.cat([cl, cl])  # guidance is on the caption; both halves keep the cluster
                sv = None if sv is None else torch.cat([sv, sv])
            c, pe, mkv, att, keys, on, cb = self.prep(pooled, words, pv, keep, geo, cl, sv)
            ps, fl = self.pos(fl.flatten(1)), fl.flatten(1)
            dt = c.dtype if not torch.is_autocast_enabled() else torch.bfloat16
            caches = [(c.new_zeros(len(pv), H, S, D // H, dtype=dt), c.new_zeros(len(pv), H, S, D // H, dtype=dt)) for _ in self.blocks]
            prev, out = torch.full((len(pv), 1), -1, device=pv.device), []
            for i in range(S):
                z = self.emb(prev, pe) + ps[:, i:i + 1] + c
                for j, (blk, (mk, mv), ca) in enumerate(zip(self.blocks, mkv, caches)):
                    z = blk(z if cb is None else z + cb[:, j], mk, mv, att, ca, i)
                lo = self.logits(z, keys, on)[:, 0]
                if cfg != 1.0:
                    lo = lo[b:] + cfg * (lo[:b] - lo[b:])
                t = torch.multinomial((lo / temp).softmax(-1), 1, generator=g)
                t = torch.where(fl[:b, i:i + 1], t, OUTT)
                out.append(t)
                prev = t if cfg == 1.0 else torch.cat([t, t])
            return torch.cat(out, 1).view(b, G4, G4)
    return M()


def aux():
    """REPA's heads: per 16 px patch to DINOv3's 768, the window's mean to SigLIP2's 1152"""
    from torch import nn
    mlp = lambda o: nn.Sequential(nn.Linear(D, 2048), nn.SiLU(), nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, o))
    return nn.ModuleDict({"d": mlp(768), "s": mlp(1152)})


def align(A, zk, fl, im_feat, pm, sv):
    """block REPA_AT's z (b, S, D) -> (patch cos to DINO over inside patches, window cos to the scene's SigLIP2)"""
    import torch
    F_ = torch.nn.functional
    g = F_.avg_pool2d(zk.view(-1, G4, G4, D).permute(0, 3, 1, 2), 4).flatten(2).transpose(1, 2)  # 4x4 blocks = 16 px
    cd = F_.cosine_similarity(A["d"](g).float(), im_feat, dim=-1)
    cd = (cd * pm).sum() / pm.sum().clamp(min=1)
    w = fl.flatten(1, 2).to(zk.dtype)[..., None]
    cs = F_.cosine_similarity(A["s"]((zk * w).sum(1) / w.sum(1).clamp(min=1)).float(), sv, dim=-1)
    has = (sv.abs().sum(-1) > 0).float()  # a scene with no stored vector is not pulled anywhere
    return cd, (cs * has).sum() / has.sum().clamp(min=1)


class Clip:
    """the held-out judge: FD of CLIP B/32 image features in the reals' 32 PCs, as dino_fd32 (gen_metrics.Suite).
    Same resize as the suite's DINO: integer NEAREST past 224, then bilinear to 224."""

    def __init__(s, dev, reals):
        import torch
        from sklearn.decomposition import PCA
        from transformers import CLIPModel
        s.m = CLIPModel.from_pretrained(CLIP, dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)
        s.dev = dev
        s.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev)[:, None, None]
        s.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev)[:, None, None]
        R = s.feats(reals)
        s.pca = PCA(32, random_state=0).fit(R)
        s.Z = s.pca.transform(R)

    def feats(s, ims):
        import torch
        F_ = torch.nn.functional
        out = []
        with torch.no_grad():
            for i in range(0, len(ims), 32):
                x = []
                for a in ims[i:i + 32]:
                    a = torch.from_numpy(np.ascontiguousarray(np.asarray(a)[..., :3])).to(s.dev).permute(2, 0, 1)[None].float() / 255
                    k = -(-224 // max(a.shape[-2:]))
                    x.append(F_.interpolate(a.repeat_interleave(k, 2).repeat_interleave(k, 3), size=(224, 224),
                                            mode="bilinear", antialias=True))
                f = s.m.get_image_features(pixel_values=((torch.cat(x) - s.mean) / s.std).bfloat16())
                out.append((f if torch.is_tensor(f) else f.pooler_output).float().cpu().numpy())
        return np.concatenate(out)

    def fd(s, ims):
        from scipy import linalg
        Z = s.pca.transform(s.feats(ims))
        c1, c2 = np.cov(Z, rowvar=False), np.cov(s.Z, rowvar=False)
        return float(((Z.mean(0) - s.Z.mean(0)) ** 2).sum() + np.trace(c1 + c2 - 2 * linalg.sqrtm(c1 @ c2).real))


def sig_vectors(ids):
    """the stored SigLIP2 image vector of every training scene, in data.pkl's order (zeros where none is stored);
    cached beside the checkpoints, so a resume does not ask the database again"""
    path = f"{OUT}/sig.npy"
    if os.path.exists(path):
        return np.load(path)
    from pad import db, dupes
    con = db.connect()
    got, v = dupes.vectors(con, device="cpu", live=False, where=f"image_id IN ({','.join(str(int(i)) for i in ids)})")
    out = np.zeros((len(ids), 1152), np.float16)
    pos = {int(i): j for j, i in enumerate(got)}
    for j, i in enumerate(ids):
        if int(i) in pos:
            out[j] = v[pos[int(i)]].numpy()
    np.save(path, out)
    return out


def retrieve(text, own, sig, skip, dev, chunk=1 << 16):
    """per bench caption the stored scene vector nearest its SigLIP2 text vector: what a deployed draw can be given,
    since it has no real image. Never the bench real itself (skip, by id) nor a copy of it (cos > 0.95 to its own crop's
    vector), nor a row with no vector. -> (unit vectors (b, 1152), text cos of each pick)"""
    import torch
    best, out = torch.full((len(text),), -2.0, device=dev), torch.zeros_like(own)
    for k in range(0, len(sig), chunk):
        v = torch.nn.functional.normalize(sig[k:k + chunk].to(dev).float(), dim=1)
        bad = ((own @ v.T) > 0.95) | (v.abs().sum(1) == 0)[None] | skip[k:k + chunk].to(dev)[None]
        m_, i_ = (text @ v.T).masked_fill(bad, -2).max(1)
        up = m_ > best
        best, out[up] = torch.where(up, m_, best), v[i_[up]]
    return out, best


def lone4(tok, fl):
    """share of inside 4 px blocks whose token no 4-neighbour has"""
    import torch
    p = torch.nn.functional.pad(tok, (1, 1, 1, 1), value=-1)
    same = (p[:, :-2, 1:-1] == tok) | (p[:, 2:, 1:-1] == tok) | (p[:, 1:-1, :-2] == tok) | (p[:, 1:-1, 2:] == tok)
    return float((~same & fl).sum() / fl.sum())


def load(dev):
    """-> maps, n1 (v1 rows, first), ids, TASTE, PARTS (v1's rows, or every row's), PV (palettes on the card), tr2 (v2's readable rows,
    None without DATA2). L2 trains on the same data through this."""
    import pickle
    import torch
    tr2 = None
    if DATA2:
        import zlib
        ix, blob = np.load(f"{DATA2}/index.npy"), np.memmap(f"{DATA2}/maps.bin", np.uint8, "r")

        class Maps:  # ponytail: decoded on the main thread, 16 blobs of ~10 KB a step; move into tmap if it shows
            def __getitem__(s, i):
                o, n, h, w = ix[i]
                return np.frombuffer(zlib.decompress(blob[o:o + n]), np.uint8).reshape(h, w)
        maps, n1, ids = Maps(), int(np.load(f"{DATA2}/n_v1.npy")), np.load(f"{DATA2}/ids.npy")
        TASTE = F.taste(np.load(f"{DATA2}/taste.npy"))
        import glob  # l4_parts2.py's parts for every row, v1's first; without it only v1's rows have a caption
        p2 = glob.glob(f"{DATA2}/parts_*.pkl")
        PARTS = pickle.load(open(p2[0], "rb")) if p2 else F.parts(ids[:n1], [""] * n1)
        PV = torch.from_numpy(np.load(f"{DATA2}/pals.npy")).to(dev)  # fp16: 2.55M palettes are 0.65 GB on the card
        tr2 = n1 + np.flatnonzero(ix[n1:, 1] > 0)  # an unreadable scene has len 0
    else:
        Dd = pickle.load(open(f"{F.SRC}/data.pkl", "rb"))
        TASTE, maps, n1, ids = F.taste(Dd["pref"]), Dd["maps"], len(Dd["maps"]), Dd["ids"]
        PARTS = F.parts(Dd["ids"], Dd["caps"])
        PV = torch.from_numpy(np.load(f"{F.SRC}/pals.npy").astype(np.float32)).to(dev)
    return maps, n1, ids, TASTE, PARTS, PV, tr2


def mix(tr, tr2, PARTS, n1):
    """one pool when every row has a caption: the half v1 / half v2 batches existed only so half of each batch could
    train the caption path, and taste is in the condition, so it, not the batch, carries v1's taste >= 3 (None: split)"""
    pool = np.concatenate([tr, tr2]) if tr2 is not None and len(PARTS) > n1 else None
    if pool is not None and os.environ.get("CLUW") == "1":
        # v2 is every gated image >= 128, not a scene set: 30.7% of it sits in SigLIP clusters with no bench scene
        # (portraits, sprite sheets), TV 0.62 to the bench mix against v1's 0.34 (coarse-to-fine.md, 2026-11-15). Each
        # row is repeated p(cluster | v1) / p(cluster | pool) times in expectation, so the draws follow v1's scene mix
        # and callers keep their uniform rng.choice. Clusters alone were not enough: a weighted v2 sample was 11 scenes in
        # 28, the rest sprite sheets, characters on flat ground and objects, so each stratum is a cluster x (scene_p >=
        # 0.5), the images table's scene score (bench 81% over it, v1 79%, v2 24%). strata.npy: 2 * nearest
        # scratchpad/sig_k64.npy centre + the scene bit.
        c = np.load(f"{DATA2}/strata.npy")
        w = (np.bincount(c[:n1], minlength=128) / n1 / np.maximum(np.bincount(c[pool], minlength=128) / len(pool), 1e-9))[c[pool]]
        k = np.floor(w * 4 + np.random.default_rng(1).random(len(pool))).astype(np.int64)  # stochastic rounding
        print(f"CLUW: {len(pool)} rows -> {k.sum()} draws' pool, effective rows {w.sum() ** 2 / (w ** 2).sum():.0f}, max weight {w.max():.1f}", flush=True)
        pool = np.repeat(pool, k)
    return pool


def train():
    import torch
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    from pad.gen.captions import compose
    maps, n1, ids, TASTE, PARTS, PV, tr2 = load(dev)
    n_ev = max(n1 // 100, 64)
    perm = np.random.default_rng(0).permutation(n1)
    ev, tr = perm[:n_ev], perm[n_ev:]  # G10's split, over v1's rows under DATA2 as well
    rng = np.random.default_rng(0)

    def batch(idx, r, flip=True, rgb=False):
        tk, ins1, geo = F.canvas([maps[i] for i in idx], r, flip)
        tk, ins1 = torch.from_numpy(tk).to(dev), torch.from_numpy(ins1).to(dev)
        geo = torch.from_numpy(np.concatenate([geo, TASTE[idx, None]], 1)).to(dev)
        out = (*blocks4(N.two(tk, 2), ins1[:, ::2, ::2].contiguous()), geo)
        if not rgb:
            return out
        # the clean canvas as G10's REPA read it: each token's own Oklab, outside the scene mid grey
        lab_ = PV[idx].float()[torch.arange(len(idx), device=dev)[:, None, None], tk, 1:]
        im = torch.where(ins1[..., None], (from_oklab(lab_) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        return (*out, im, (torch.nn.functional.avg_pool2d(ins1[:, None].float(), 16).flatten(1) > 0.5).float())

    import l2_ar as L2
    from pad.gen.colour import from_oklab
    b, tx = L2.bench(dev)  # the bench L2 reads: real 4 px maps, centre crops, G9's hop, the suite
    l2 = L2.net().to(dev).eval()
    l2.load_state_dict(torch.load(os.environ.get("L2CK", f"{OUT}/l2_eval.pt"), map_location=dev)["ema"])
    clip = Clip(dev, [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]])
    if REPA or CLU or SIGC:
        SIG = torch.from_numpy(np.load(f"{DATA2}/sig.npy") if DATA2 else sig_vectors(ids))
    if CLU:
        C_ = torch.from_numpy(np.load("scratchpad/sig_k64.npy")).float()
        CL = torch.cat([torch.where(s_.abs().sum(1) > 0, (s_.float() @ C_.T).argmax(1), NC)
                        for s_ in SIG.split(1 << 16)]).to(dev)  # chunked: 2.55M rows in fp32 would be 11.7 GB
        BCL = torch.from_numpy(b["suite"].Sc[0]).long().to(dev)
        print(f"clusters: {int((CL < NC).sum())} rows, {len(set(CL.tolist()))} of {NC + 1} used; bench "
              f"{len(set(BCL.tolist()))}", flush=True)
    if SIGC:  # the bench's own real crop, as BCL is for CLU
        BSV = torch.nn.functional.normalize(torch.from_numpy(b["suite"].S).float(), dim=1).to(dev)
        # BSV is the bench real's own image vector, which deploy never has, so the draws read their condition back (owner,
        # 2026-11-14 23:40). The fair arm is RET, the nearest stored scene to the caption (IC-GAN / retrieval-augmented
        # diffusion); "zero" draws with none. The first arm of SIGC_ARMS picks best.pt; the first eval runs all three once.
        import json
        RET, rc = retrieve(b["pooled"].float(), BSV, SIG, torch.from_numpy(np.isin(ids, json.load(open(F.G.BENCH_IDS)))), dev)
        ARMS = os.environ.get("SIGC_ARMS", "ret").split(",")
        SVA = {"own": BSV, "ret": RET, "zero": None}
        print(f"retrieved vectors: text cos {float(rc.mean()):.3f}, cos to the bench real's own {float((RET * BSV).sum(1).mean()):.3f} "
              f"(a random other real {float((BSV * BSV.roll(1, 0)).sum(1).mean()):.3f})", flush=True)
    if REPA:
        dino = F.Dino(dev)  # host fp16, 0.3 GB
        print(f"stored SigLIP2 vectors for {int((SIG.abs().sum(1) > 0).sum())} of {len(SIG)} scenes", flush=True)

    ne = 512  # held-out windows the loss is read on
    r1 = np.random.default_rng(1)
    ev_b = [batch(ev[i:i + 64], r1, False) for i in range(0, ne, 64)]
    ev_c = [tx.enc([F.full(PARTS[j]) for j in ev[i:i + 64]]) for i in range(0, ne, 64)]
    ev_s = [tx.enc([F.full(PARTS[j]) for j in np.roll(ev[:ne], 1)[i:i + 64]]) for i in range(0, ne, 64)]

    m, A = net().to(dev), aux().to(dev)
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params (+{sum(p.numel() for p in A.parameters()) / 1e6:.1f}M "
          f"REPA heads), {len(tr)} train, batch {BATCH}", flush=True)
    NEW = ("clu", "sigc")  # their own optimiser, so a resume from before them keeps opt's state
    opt = torch.optim.AdamW([p for n, p in m.named_parameters() if not n.startswith(NEW)], 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    opt_c = torch.optim.AdamW([p for n, p in m.named_parameters() if n.startswith(NEW)], 3e-4, betas=(0.9, 0.95), weight_decay=0.0) if CLU or SIGC else None
    opt_a = torch.optim.AdamW(A.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(EMA))
    ck = torch.load(os.environ["RESUME"], map_location="cpu") if os.environ.get("RESUME") else {}
    if ck:
        new = (CLU and "clu.weight" not in ck["m"] or CLU_ALL and "clu_b.weight" not in ck["m"]
               or SIGC and "sigc.weight" not in ck["m"])  # new codes start at zero
        m.load_state_dict(ck["m"], strict=not new), ema.module.load_state_dict(ck["ema"], strict=not new)
        opt.load_state_dict(ck["opt"])
        if opt_c and "clu_opt" in ck and len(ck["clu_opt"]["state"]) == len(opt_c.param_groups[0]["params"]):
            opt_c.load_state_dict(ck["clu_opt"])
        if "aux" in ck:
            A.load_state_dict(ck["aux"]), opt_a.load_state_dict(ck["aux_opt"])
    # best is the held-out judge's: struct and named read near the floor on layouts without objects (sheet5)
    step, t_train, best = ck.get("step", 0), ck.get("t", 0.0), ck.get("best_clip", 1e9)
    if SIGC and ck.get("best_arm") != os.environ.get("SIGC_ARMS", "ret").split(",")[0]:
        best = 1e9  # a best judged on another arm's draws is not this one's
    done_arms = []
    step_a = ck.get("step_a", 0)  # the heads' own steps: a pre-REPA resume ramps them in from zero

    def ce(net_, tok, fl, cond, idx, geo, keep, rep=False, drop=False, nosv=False):
        cl = sv = None
        if CLU:
            cl = CL[idx]
            cl = torch.where(torch.rand(len(cl), device=dev) < 0.1, NC, cl) if drop else cl
        if SIGC and not nosv:
            sv = SIG[idx].to(dev).float()
            sv = sv * (torch.rand(len(sv), 1, device=dev) > 0.1) if drop else sv
        with torch.autocast("cuda", torch.bfloat16):
            lo = net_(tok, fl, *cond, PV[idx].float(), keep, geo, rep=rep, cl=cl, sv=sv)
        lo, zk = lo if rep else (lo, None)
        l = torch.nn.functional.cross_entropy(lo[fl.flatten(1)], tok.flatten(1)[fl.flatten(1)])
        return (l, zk) if rep else l

    def evaluate(net_, tag, draw=True):
        net_.eval()
        with torch.no_grad():
            one = torch.ones(64, device=dev)
            lc = np.mean([float(ce(net_, *ev_b[k][:2], ev_c[k], ev[k * 64:(k + 1) * 64], ev_b[k][2], one)) for k in range(len(ev_b))])
            ls = np.mean([float(ce(net_, *ev_b[k][:2], ev_s[k], ev[k * 64:(k + 1) * 64], ev_b[k][2], one)) for k in range(len(ev_b))])
            print(f"held-out {tag} ce {lc:.4f}, shuffled caption {ls:.4f} (caption explains {(ls - lc) / ls:.2%})", flush=True)
            if SIGC:  # does it read the vector: the same held-out windows with it dropped
                lz = np.mean([float(ce(net_, *ev_b[k][:2], ev_c[k], ev[k * 64:(k + 1) * 64], ev_b[k][2], one, nosv=True)) for k in range(len(ev_b))])
                print(f"held-out {tag} without the vector {lz:.4f} (vector explains {(lz - lc) / lz:.2%})", flush=True)
            if not draw:
                net_.train()
                return None
        arms = [None]
        if SIGC:
            arms = ARMS[:1] if done_arms else ARMS + [a for a in SVA if a not in ARMS]
            done_arms.append(1)
        for arm in reversed(arms):  # the judged arm last, so its cf is returned
          sv_ = SVA[arm] if SIGC else None
          tag_ = f"{tag}" if arm in (None, arms[0]) else f"{tag}:{arm}"
          with torch.no_grad():
            t0, toks, ims = time.time(), [], []
            with torch.autocast("cuda", torch.bfloat16):
                for i in range(0, len(b["ins"]), 32):
                    s = slice(i, i + 32)
                    keep = torch.ones(len(b["pv"][s]), device=dev)
                    t4 = net_.sample(b["f4"][s], b["pooled"][s], b["words"][s], b["pv"][s], keep, b["geo"][s], TEMP, i, CFG,
                                     BCL[s] if CLU else None, sv_[s] if sv_ is not None else None)
                    cells = l2.sample(b["fl2"][s], b["pooled"][s], b["words"][s], b["pv"][s], keep, b["geo2"][s], t4, b["yx"][s], 0.85, i)
                    ims += [T.fill(t_, o_) for t_, o_ in zip(L2.hop(b, cells, i), b["own"][s])]
                    toks.append(t4)
            ts = time.time() - t0
            s = b["suite"].cheap(ims)[0]
            s["struct_auc"] = F.struct_auc(ims, b["real_f"])
            s["clip_fd32"] = cf = clip.fd(ims)
          print(f"lone4 {tag_} {lone4(torch.cat(toks), b['f4']):.3f} (real {lone4(b['t4'], b['f4']):.3f}), draw {ts:.0f} s", flush=True)
          print(f"suite {tag_} " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()), flush=True)
        net_.train()
        return cf

    def draws():
        pool = mix(tr, tr2, PARTS, n1)
        while True:
            i_ = rng.choice(pool, BATCH) if pool is not None else np.concatenate([rng.choice(tr, BATCH // 2), rng.choice(tr2, BATCH - BATCH // 2)]) if DATA2 else rng.choice(tr, BATCH)
            yield i_, [[c for c in compose(PARTS[i], rng).split("\n\n") if c] if i < len(PARTS) else ["pixel art"] for i in i_]  # keep 0 hides it

    from pad import util
    conds = util.tmap(lambda d: (d[0], tx.enc(d[1])), draws(), workers=2, ahead=2)
    if os.environ.get("EVAL0") == "1":
        evaluate(ema.module, "ema0")
    if os.environ.get("EVAL_GRID"):  # "cfg:temp,...": the judged arm only, one draw set per setting, no training
        done_arms.append(1)
        for g_ in os.environ["EVAL_GRID"].split(","):
            globals()["CFG"], globals()["TEMP"] = map(float, g_.split(":"))
            print(f"== cfg {CFG} temp {TEMP}", flush=True)
            evaluate(ema.module, "ema")
        return
    last_save = last_eval = t_train
    t0, cd, cs = time.time(), torch.zeros(()), torch.zeros(())
    while t_train < TRAIN_S:
        idx, cond = next(conds)
        tok, fl, geo, *rgb = batch(idx, rng, rgb=REPA)
        for gp in opt.param_groups:  # constant LR after warmup, as the G10 line trains
            gp["lr"] = 3e-4 * min(1, (step + 1) / 1000)
        keep = (torch.rand(BATCH, device=dev) > 0.1).float() * torch.from_numpy(idx < len(PARTS)).to(dev)
        l, zk = ce(m, tok, fl, cond, idx, geo, keep, rep=True, drop=True)
        lt = l
        if REPA:
            ramp = min(1, (step_a + 1) / 1000)  # fresh heads on a trained trunk: their first pulls are noise
            for gp in opt_a.param_groups:
                gp["lr"] = 3e-4 * ramp
            with torch.autocast("cuda", torch.bfloat16):
                cd, cs = align(A, zk, fl, dino(rgb[0]), rgb[1], SIG[idx].to(dev).float())
            lt = l + LAM * ramp * ((1 - cd) + (1 - cs))
        opt.zero_grad(set_to_none=True), opt_a.zero_grad(set_to_none=True)
        if opt_c:
            opt_c.zero_grad(set_to_none=True)
        lt.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if opt_c:
            opt_c.step()
        if REPA:
            torch.nn.utils.clip_grad_norm_(A.parameters(), 1.0)
            opt_a.step()
            step_a += 1
        ema.update_parameters(m)
        step += 1
        if step % 50:
            continue
        torch.cuda.synchronize()
        t_train += time.time() - t0
        if step % 200 == 0:
            print(f"step {step} train {t_train / 60:.1f} min ce {float(l):.4f} repa dino cos {float(cd):.3f} siglip cos "
                  f"{float(cs):.3f} mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        t0 = time.time()
        stop = os.path.exists(f"{OUT}/stop")
        ev_ = t_train - last_eval >= (600 if last_eval == 0 else EVAL_S) or t_train >= TRAIN_S
        if stop or ev_ or t_train - last_save >= 600:
            last_save = t_train
            if ev_ and not stop:
                last_eval = t_train
                evaluate(m, "raw", draw=False)
                e = evaluate(ema.module, "ema")
                best = min(best, e)
            ck = {"m": m.state_dict(), "ema": ema.module.state_dict(), "opt": opt.state_dict(), "aux": A.state_dict(),
                  "aux_opt": opt_a.state_dict(), **({"clu_opt": opt_c.state_dict()} if opt_c else {}), "step": step, "step_a": step_a, "t": t_train, "best_clip": best,
                  **({"best_arm": ARMS[0]} if SIGC else {})}
            torch.save(ck, f"{OUT}/last.tmp")
            os.replace(f"{OUT}/last.tmp", f"{OUT}/last.pt")
            if ev_ and not stop and e == best:
                torch.save(ck, f"{OUT}/best.pt")
            print(f"save step {step} (best clip_fd32 {best:.4f}){' eval' if ev_ and not stop else ''}", flush=True)
            if stop:
                os.remove(f"{OUT}/stop")
                break
            torch.cuda.empty_cache()
            t0 = time.time()
    print("train done", flush=True)


def check():
    """CPU, synthetic: tokens match F.coarse's, the cached sampler's logits equal the teacher-forced ones, gradients
    reach everything, and masked slots are never drawn"""
    import torch
    global D, DEPTH, G4, CKPT, REPA_AT
    torch.manual_seed(0)
    b_ = 3
    two = torch.randint(0, T.NT, (b_, F.L, F.L, 2))
    pv = torch.rand(b_, T.NT, 4)
    pv[..., 0] = (pv[..., 0] > 0.3).float()
    two[..., 0] = torch.where(pv[..., 0].gather(1, two[..., 0].flatten(1)).view_as(two[..., 0]) > 0, two[..., 0], 0)
    pv[:, 0, 0] = 1
    ins = torch.zeros(b_, F.L, F.L, dtype=torch.bool)
    ins[:, :100, :90] = True
    tok, fl = blocks4(two, ins)
    x1 = F.encode(two, pv)
    co = F.coarse(x1, ins, pv)
    assert torch.allclose(coarse_of(tok, fl, pv), co, atol=1e-5), "4 px tokens are G10l's coarse map"
    print("coarse map matches F.coarse at CPX", F.CPX)
    D, DEPTH, G4, CKPT, REPA_AT = 48, 2, 8, False, 1  # small, so the cached loop is quick
    m = net().eval()
    if CLU_ALL:  # a trained code, so the sampler-equals-teacher check reads it
        torch.nn.init.normal_(m.clu_b.weight, std=0.5)
    kw = {"sv": torch.randn(b_, 1152)} if SIGC else {}
    if SIGC:
        torch.nn.init.normal_(m.sigc.weight, std=0.05)
    tok, fl = tok[:, :8, :8], fl[:, :8, :8]
    fl[0, 7, 5:] = False
    args = (torch.randn(b_, 1152), torch.randn(b_, 64, 1152), pv, torch.ones(b_), torch.rand(b_, 5))
    t = m.sample(fl, *args, seed=1, **kw)
    assert ((t == OUTT) == ~fl).all() and pv[..., 0].gather(1, t.clamp(max=T.NT - 1).flatten(1))[fl.flatten(1)].min() > 0
    t2 = m.sample(fl, *args, seed=1, cfg=3.0, **kw)
    assert ((t2 == OUTT) == ~fl).all() and pv[..., 0].gather(1, t2.clamp(max=T.NT - 1).flatten(1))[fl.flatten(1)].min() > 0
    lt = m(t, fl, *args, **kw)  # teacher-forced on the drawn sequence must give the logits the sampler drew from
    c, pe, mkv, att, keys, on, cb = m.prep(*args, **kw)
    ps = m.pos(fl.flatten(1))
    caches = [(torch.zeros(b_, H, 64, D // H), torch.zeros(b_, H, 64, D // H)) for _ in m.blocks]
    prev, inc = torch.full((b_, 1), -1), []
    for i in range(64):
        z = m.emb(prev, pe) + ps[:, i:i + 1] + c
        for j, (blk, (mk, mv), ca) in enumerate(zip(m.blocks, mkv, caches)):
            z = blk(z if cb is None else z + cb[:, j], mk, mv, att, ca, i)
        inc.append(m.logits(z, keys, on))
        prev = t.flatten(1)[:, i:i + 1]
    inc = torch.cat(inc, 1)
    assert torch.allclose(inc, lt, atol=1e-4), float((inc - lt).abs().max())
    m.train()
    torch.nn.functional.cross_entropy(m(t, fl, *args, **kw)[fl.flatten(1)], t.flatten(1)[fl.flatten(1)]).backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum()]
    assert dead == ["spec"] or not dead or set(dead) <= {"spec"}, dead
    m.zero_grad()
    A = aux()
    lo, zk = m(t, fl, *args, rep=True)
    assert torch.equal(lo, m(t, fl, *args)) and zk.shape == (b_, 64, D)
    sv = torch.randn(b_, 1152)
    sv[2] = 0  # no stored vector: left out of the mean
    cd, cs = align(A, zk, fl, torch.randn(b_, 4, 768), torch.tensor([[1., 1, 0, 1]] * b_), sv)
    assert -1 <= float(cd) <= 1 and -1 <= float(cs) <= 1
    (2 - cd - cs).backward()
    assert all(p.grad is not None for p in A.parameters()) and m.blocks[0].qkv.weight.grad.abs().sum() > 0
    assert m.blocks[1].qkv.weight.grad is None or not m.blocks[1].qkv.weight.grad.abs().sum(), "REPA reads block REPA_AT only"
    print("check ok: cached sampling equals teacher forcing, OUT forced outside, absent slots never drawn, REPA reaches its block")


if __name__ == "__main__":
    {"train": train, "check": check}[sys.argv[1]]()

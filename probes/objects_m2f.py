"""Entry 118's instance model: Mask2Former (Swin-tiny, COCO instance weights)
fine-tuned on `objects_bank`'s exact composites to two classes, "object" and
"text": lettering standing on the backdrop is not an object (entry 126), and
a class of its own leaves it out of the cut in the same forward pass.

The seam channel on bg.student failed twice: its head marked drawn edges, not
object borders (precision 0.196), because telling where one object ends takes
knowing what the objects are (§ 14he). A query-based instance model answers
"which pixels are one thing" directly, and the alpha composites label that
exactly. Real images have no instance labels, so they are not trained on; the
student's mask is kept as the subject in the `split` decode for that reason.

The first run (40k steps, stopped at 20k) learned the composites, 382/500, but
not real images: on the deck it took a real sheet's flat backdrop for an object
and moved 33 of 78 rights (§ 14he). `--init=` fine-tunes from those weights
with real images in every batch. Their ToonOut mask has no instances, but it
does say which pixels no object may claim, so the loss there is BCE + dice of
the instances' union (noisy-or of class prob x mask prob over the queries)
against it. And ToonOut's backdrop is a real one: a third of composites are
laid on a subject-free rectangle cut from a training real image, in place of
a flat, checker or scene backdrop.

    ./gpu-job.sh obj-m2f .venv/bin/python probes/objects_m2f.py [steps]
    ./gpu-job.sh obj-m2f-real .venv/bin/python probes/objects_m2f.py 8000 --init=scratchpad/obj_m2f/step20000.pt
    PAD_DEVICE=cpu .venv/bin/python probes/objects_m2f.py --smoke     # every code path
    .venv/bin/python probes/objects_m2f.py --load=scratchpad/obj_m2f_cards5/best.pt --pseudo=4000   # labels for --eomt
    ./gpu-job.sh obj-eomt .venv/bin/python probes/objects_m2f.py 8000 --eomt --tree --queries=200
    .venv/bin/python probes/objects_m2f.py --load=scratchpad/obj_eomt_tree/best.pt --eomt --fp8   # FP8 inference
    .venv/bin/python probes/objects_m2f.py --load=PATH                # decks only
    .venv/bin/python probes/objects_m2f.py --load=PATH --deck         # the owner's deck only
    .venv/bin/python probes/objects_m2f.py --load=PATH --deal=N       # N fresh cards cut by it, to /label?q=obj
    .venv/bin/python probes/objects_m2f.py --load=PATH --deal=N --deck=m2f2   # a new model's uniform deck
    .venv/bin/python probes/objects_m2f.py --load=PATH --deal=N --hard        # the N it is least sure of of 4N
    .venv/bin/python probes/objects_m2f.py --load=PATH --deal=800 --hard --window --deck=hard3 --seed=4 --width=10   # long and multi-piece first, gated
    ./gpu-job.sh obj-m2f-cards3 .venv/bin/python probes/objects_m2f.py 8000 --cards --queries=200 --init=PATH
    .venv/bin/python probes/objects_m2f.py --load=PATH --montage      # GIF montages: whole sheet vs per frame
    .venv/bin/python probes/objects_m2f.py --load=PATH --tiles        # the m2f deck: what overlapping tiles add

Yardsticks: the 500 held-out composites (bg.student's islands 180/500, a
perfect seam head 425), decoded as the model's own instances (`m2f`) and as
the student's pieces parted by them (`split`); subject IoU of the instances'
union on bg_distill's held-out real images; at the end, which of the obj
deck's 100 student cards move (stored 78 right) and img/s beside nvidia-smi.
"""
import functools, json, os, string, subprocess, sys, time
from pathlib import Path
# EoMT-L's step peaks at ~11.7 GB of the card's 12: without expandable
# segments the smoke's steps 2-4 all failed to allocate, on fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "probes")
import torch
import torch.nn.functional as F
from PIL import Image

from pad import bg, objects, pg, util
import objects_bank
from objects_bank import SMOKE, SIZE, PIX, VAL, HELD, REAL, T, N_REAL, real_paths, composite, db

LOAD = next((a[7:] for a in sys.argv if a.startswith("--load=")), None)
INIT = next((a[7:] for a in sys.argv if a.startswith("--init=")), None)
# entry 127: EoMT-DINOv3-L in place of Swin-T. Five Swin-T fine-tunes sat at
# 77-81/101 fair, and EoMT's encoder read "same object" best of seven frozen
# ones (0.853 against Swin-T's 0.632, probes/backbones.py). It trains from
# COCO on everything at once - composites, the real union loss and the cards -
# since the three-stage Swin curriculum was there to rescue a small encoder
EOMT = "--eomt" in sys.argv
# with --eomt: a parent pointer per query and a third class, "part" (entry
# 127 phase 2). Trees come from exact labels only: an item laid over a
# bearer's edge, and a recolour family's colour sets
TREE = "--tree" in sys.argv
# --pairs: the owner's pair cards as real parts in the parent loss (PAIR_P)
PAIRS_ON = "--pairs" in sys.argv
# --no-dial: composites as they were before `objects.dial` and the three-level
# trees, the control a harder recipe is read against. --name= keeps two
# recipes with one set of model flags in two folders
NODIAL = "--no-dial" in sys.argv
NAME = next((a[7:] for a in sys.argv if a.startswith("--name=")), "")
if NODIAL:
    objects.dial = lambda rng: set()
FP8 = "--fp8" in sys.argv       # torchao float8 training on the encoder's Linears (entry 129)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
STEPS = 0 if LOAD else 4 if SMOKE else int(args[0]) if args else 40_000
# --stop=N ends after N steps of a STEPS-long schedule: the FP8 arm is read
# against the bf16 run's own step-N eval, so both saw the same learning rates
STOP = int(next((a[7:] for a in sys.argv if a.startswith("--stop=")), STEPS))
BATCH = 2 if SMOKE else 4        # 8 ran out of the card's 12 GB on its first step
# EoMT-L at 640 is 0.54 s and 9.8 GiB for a step of 2 with checkpointing
# (probes/eomt_gate.py): every group goes through in chunks of 2. At 960
# (2.25x the tokens) a chunk of 2 ran out of memory on every step: --chunk=1
# By 2026-10-08 a chunk of 2 at 640 ran out on most steps too (the 10-06 runs sat at
# 11.7 of 12 GB and skipped 2%); --chunk=1 is 9.6 GB, 1.79 s/step against 1.72, none skipped
ADAM8 = "--adam8" in sys.argv
CHUNK = int(next((a[8:] for a in sys.argv if a.startswith("--chunk=")), 2 if EOMT else BATCH))
# evals by the clock, not by step: 2,000 steps was 1.8 h of EoMT-L at 896 with no
# checkpoint, and the run stopped at 1,400 lost all of it. An eval is ~1.5 min (the
# s/step average over the step-2000 one), so every 30 min is ~5% at any model size
EVAL_S = 0 if SMOKE else 30 * 60
LR = 5e-5 if INIT else 1e-4
LLRD = 0.8          # EoMT's layer-wise decay: block i of L trains at LR x 0.8^(L-1-i)
# --freeze=N: the patch embedding and the first N blocks do not train. Under
# LLRD block 0 of L already trains at 0.6% of LR and block 12 at 8.6%, so
# their backward pass is most of a step spent on weights that barely move
FREEZE = int(next((a[9:] for a in sys.argv if a.startswith("--freeze=")), 0))
UNION = 5.0         # the union loss's weight: Mask2Former's own mask and dice weights are 5
PARENT = 2.0        # the parent pointer's cross-entropy, at the class loss's weight
# --small / --base: the same EoMT-DINOv3 at ViT-S (12 blocks, 384 wide) or
# ViT-B (12, 768), to iterate on a training recipe at a fraction of L's 3.3
# s/step before L trains the winner. Below L only the COCO panoptic heads are
# published; the class head is re-initialised either way. A --load says it too
SCALE = "small" if "--small" in sys.argv else "base" if "--base" in sys.argv else "large"
REPO = f"tue-mps/eomt-dinov3-coco-{'instance' if SCALE == 'large' else 'panoptic'}-{SCALE}-640" if EOMT else "facebook/mask2former-swin-tiny-coco-instance"
DECK = "--deck" in sys.argv
CARDS = "--cards" in sys.argv
MONTAGE = "--montage" in sys.argv
TILES = "--tiles" in sys.argv
DENSE = 40      # with --tiles: pieces in the whole cut before a sheet is tiled
HARD = "--hard" in sys.argv     # with --deal: the cards the model is least sure of
# with --deal: the deck's tag. A new model's uniform deck gets its own, so its rate is its own
DECK_TAG = next((a[7:] for a in sys.argv if a.startswith("--deck=")), "hard" if HARD else "m2f")
DEAL = int(next((a[7:] for a in sys.argv if a.startswith("--deal=")), 0))   # with --load: deal N cards cut by the model
# the deal's hash sample: decks 1 and 2 drew theirs, and seed 2 has 1,893 undealt
# left, under the 4N an 800-card --hard deck ranks
SEED = int(next((a[7:] for a in sys.argv if a.startswith("--seed=")), 2 if HARD else 1))
# with --deal: the hash slice in thousandths. The captioners' gate keeps ~1 in 7
# student images (`objects.deal`), so a gated 800-card --hard deck needs ~10
WIDTH = int(next((a[8:] for a in sys.argv if a.startswith("--width=")), 1))
# with --load: cut N uniform unlabelled student images and keep the ones flips agree on, as labels (PSEUDO)
# phase 1 proper: the encoder alone, without cards5's own cut as 40% of the
# card samples (the tree+pseudo run sat at fair 70-75, below its teacher's 77)
NOPSEUDO = "--no-pseudo" in sys.argv
PSEUDO_N = int(next((a[9:] for a in sys.argv if a.startswith("--pseudo=")), 0))
# the union loss's blanket: on 82% of tree-val top-level objects a larger kept
# mask held the object (parent by containment, roots 0.180) - one query over
# the whole subject satisfies a noisy-or for free. Top-level objects partition
# the subject, so their p x mask may not sum past 1 at a pixel (`union_loss`)
OVERLAP = float(next((a[10:] for a in sys.argv if a.startswith("--overlap=")), 0))
SHARE = float(next((a[8:] for a in sys.argv if a.startswith("--share=")), 0.2))     # with --load: only the deck, which the CPU reads in minutes
# a --load writes its deck cuts beside the weights it read, so no run's cuts overwrite another's;
# _sheets marks the runs trained on big sheets (2026-10-06), so none lands on an older run's folder
OUT = Path(LOAD).with_suffix("") / f"share{SHARE}" if LOAD else \
    Path(f"scratchpad/obj_eomt{'_tree' if TREE else ''}{'_nopseudo' if NOPSEUDO else ''}{'_fp8' if FP8 else ''}"
         f"{f'_pix{SIZE}' if PIX else ''}{'_overlap' if OVERLAP else ''}{'_sheets' if objects_bank.SHEET_P else ''}"
         f"{'' if SCALE == 'large' else '_' + SCALE}{'_' + NAME if NAME else ''}") if EOMT else \
    Path("scratchpad/obj_m2f_cards" if CARDS else "scratchpad/obj_m2f_real" if INIT else "scratchpad/obj_m2f")
OUT.mkdir(parents=True, exist_ok=True)
# EoMT trains on every source from step 0
CARDS, INIT = CARDS or (EOMT and not LOAD), INIT or (EOMT and not LOAD)
dev = util.device()
amp = dict(device_type=str(dev).split(":")[0], dtype=torch.bfloat16, enabled=str(dev).startswith("cuda"))
torch.set_float32_matmul_precision("high")   # TF32 for what autocast leaves in fp32 (the union loss)

from transformers import AutoModelForUniversalSegmentation
QK = ("query.weight",) if EOMT else \
    ("model.transformer_module.queries_embedder.weight", "model.transformer_module.queries_features.weight")
# an --eomt run's INIT is set above only to switch the real images on: it starts from COCO
SD = torch.load(LOAD or INIT, map_location="cpu") if LOAD or (INIT and not EOMT) else None
# a scene with more objects than queries is not trained on, and cut it leaves
# the rest dark: the COCO head's 100 were all 9 of the m2f deck's MISSED
# (--queries=200). A loaded model keeps the count it was trained with
QUERIES = len(SD[QK[0]]) if LOAD else int(next((a[10:] for a in sys.argv if a.startswith("--queries=")), 100))
# text is the second class (entry 126). A one-class checkpoint gains its row
# between object and no-object as a copy of the object row 4 logits down, so
# at step 0 nothing is text and the object cut is the checkpoint's own.
# "part" is the third, under --tree: a query that is a piece of another
LABELS = len(SD["class_predictor.bias"]) - 1 if LOAD else 3 if TREE else 2
TREE = TREE or LABELS == 3
if SD is not None and len(SD["class_predictor.bias"]) - 1 < LABELS:
    w, b, e = SD["class_predictor.weight"], SD["class_predictor.bias"], SD["criterion.empty_weight"]
    SD["class_predictor.weight"] = torch.cat([w[:1], w[:1], w[1:]])
    SD["class_predictor.bias"] = torch.cat([b[:1], b[:1] - 4, b[1:]])
    SD["criterion.empty_weight"] = torch.cat([e[:1], e[:1], e[1:]])
NAMES = ["object", "text", "part"][:LABELS]
FRESH_Q = EOMT and not LOAD and SCALE != "large" and QUERIES <= 200
m2f = AutoModelForUniversalSegmentation.from_pretrained(
    REPO, num_labels=LABELS, id2label=dict(enumerate(NAMES)), label2id={n: k for k, n in enumerate(NAMES)},
    **{} if FRESH_Q else {"num_queries": QUERIES}, ignore_mismatched_sizes=True).to(dev)
if FRESH_Q:
    # the panoptic heads carry 200 trained queries: keep the first QUERIES of
    # them rather than let a count mismatch re-draw every one at random
    m2f.query = torch.nn.Embedding.from_pretrained(m2f.query.weight[:QUERIES].detach().clone(), freeze=False)
    m2f.config.num_queries = QUERIES
if TREE:
    class Parent(torch.nn.Module):
        """p(parent = j) for each query over the other queries and a root slot:
        a bilinear q_i A B^T q_j, the learned pair readout that read "same
        object" at 0.853 on EoMT's frozen features (probes/backbones.py),
        made a head. Registered on the model so it saves and trains with it."""
        def __init__(self, d=m2f.config.hidden_size, k=256):
            super().__init__()
            self.a, self.b, self.root = torch.nn.Linear(d, k), torch.nn.Linear(d, k), torch.nn.Linear(d, 1)

        def forward(self, q):
            s = self.a(q) @ self.b(q).transpose(1, 2) / self.a.out_features ** 0.5
            s = s.masked_fill(torch.eye(q.shape[1], dtype=torch.bool, device=q.device), float("-inf"))
            return torch.cat([s, self.root(q)], -1).float()      # (B, Q, Q + 1): the last column is root
    m2f.parent_head = Parent().to(dev)
if EOMT:
    # the checkpoint's attn_mask_probs is -1 in all four blocks: masked
    # attention was annealed off in COCO training, so neither train nor eval
    # masks (the forward skips it at <= 0 in eval, and disables every query's
    # mask at < 1 in train). Left as loaded, the two read alike
    assert (m2f.attn_mask_probs <= 0).all(), m2f.attn_mask_probs
    m2f.grid_size = (SIZE // 16, SIZE // 16)     # the config's is 640's; --size= trains at another
    if STEPS:
        # its layers are GradientCheckpointingLayers but the class does not say
        # so: without it a step of 2 at 640 does not fit beside the optimizer
        type(m2f).supports_gradient_checkpointing = True
        m2f.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if amp["enabled"]:
        # per block, so the state_dict keys stay the checkpoint's: 0.54 -> 0.48
        # s/step, 24.8 -> 32.9 img/s at batch 8 (probes/eomt_gate.py). The one
        # forward is seen with and without a mask, in train and eval and at
        # batch 1, 2 and 16: the default 8 recompiles ran out in the gate
        torch._dynamo.config.recompile_limit = 64
        for layer in m2f.layers:
            layer.compile()
if SD is not None:
    for k in QK:
        # new queries start random at the trained ones' scale. Near-copies of
        # trained ones (noise 0.01 sd) cut the same object twice: held cards
        # 23 -> 10 of 30 before a step, against 22 random
        old = SD[k]
        if len(old) < QUERIES:
            SD[k] = torch.cat([old, old.std() * torch.randn(QUERIES - len(old), old.shape[1])])
    m2f.load_state_dict(SD)
if FP8 and LOAD:
    # entry 129: FP8 training ties bf16 at batch 2 (0.44 s/step both, fused
    # AdamW) and frees no memory, so it is only used where it pays - inference, +19%
    from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig, PerRow
    # PerRow refuses fp32 weights, and the trainer's checkpoint is fp32 master weights
    m2f.layers.to(torch.bfloat16)
    quantize_(m2f, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
              filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and fqn.startswith("layers."))
base = bg.student()

if TREE:
    # the parent loss needs the final layer's matching. The criterion runs
    # once per layer, the final one last, so the last indices stashed are it
    _match = m2f.criterion.matcher.forward
    def _stash(*a, **k):
        m2f.indices = _match(*a, **k)
        return m2f.indices
    m2f.criterion.matcher.forward = _stash

    def _labels(class_queries_logits, class_labels, indices):
        """The class loss with an unmatched query free to be a part: the
        labels name a handful of parts at most, so a query on an unlabelled
        hand is not a mistake, and plain CE would call it one."""
        c = m2f.criterion
        lp = class_queries_logits.float().log_softmax(-1)
        B, Q, _ = lp.shape
        tgt = torch.full((B, Q), LABELS, dtype=torch.long, device=lp.device)
        b, q = c._get_predictions_permutation_indices(indices)
        tgt[b, q] = torch.cat([t[j] for t, (_, j) in zip(class_labels, indices)])
        hit = lp.gather(-1, tgt[..., None])[..., 0]
        free = torch.logsumexp(lp[..., [2, LABELS]], -1)
        w = c.empty_weight[tgt]
        nll = -torch.where(tgt == LABELS, free, hit) * w
        return {"loss_cross_entropy": nll.sum() / w.sum()}
    m2f.criterion.loss_labels = _labels


def parent_loss(o, parents):
    """Cross-entropy of each matched query's pointer against its target's
    parent's query, or root. A target whose parent is -2 is unsupervised
    below the top level and takes no loss."""
    logit = m2f.parent_head(o.last_hidden_state[:, :QUERIES])
    rows, cols = [], []
    for b, ((qi, ti), par) in enumerate(zip(m2f.indices, parents)):
        q_of = dict(zip(ti.tolist(), qi.tolist()))
        for q, t in zip(qi.tolist(), ti.tolist()):
            p = int(par[t])
            if p == -1 or p in q_of:
                rows.append((b, q))
                cols.append(QUERIES if p == -1 else q_of[p])
    if not rows:
        return logit.sum() * 0
    b, q = zip(*rows)
    return F.cross_entropy(logit[list(b), list(q)], torch.tensor(cols, device=logit.device))


def _big(lab):
    if PIX:
        return objects_bank.pix_label(lab.astype(np.int32), SIZE)
    return np.asarray(Image.fromarray(lab.astype(np.int32)).resize((SIZE, SIZE), Image.NEAREST))


def masks(inst, txt=frozenset()):
    """((n, SIZE, SIZE) float instance masks at the input's size, NEAREST,
    (n,) classes, 1 for the ids in `txt`, (n,) parents, all root), or None:
    every flat label - a composite's sprites, a graded card's pieces - is the
    top level, which is what the owner graded."""
    big = _big(inst)
    ks = [k for k in np.unique(big) if k]
    return (torch.from_numpy(np.stack([big == k for k in ks]).astype(np.float32)),
            torch.tensor([int(k in txt) for k in ks]), torch.full((len(ks),), -1)) if ks else None


# --- trees: an item laid over a bearer's edge -------------------------------------------------

# SigLIP2 zero-shot over the sprite bank, ranked by margin and cut where the
# contact sheet stops being items (probes/objects_attach.py, --item=880)
_att = json.loads(Path("scratchpad/obj_attach.json").read_text()) if TREE else {}
_spr = dict(objects_bank.SPR[0] + objects_bank.SPR[1])
ATTACH = [[[(i, _spr[i]) for i in _att.get(g, []) if i in _spr and (i % 10 > 0) == (s == 0)]
           for g in ("item", "bearer")] for s in (0, 1)]
# a smoke's 400-sprite bank holds none of them: any sprite stands in, for the code paths
ATTACH = [a if all(a) else [objects_bank.SPR[s]] * 2 for s, a in enumerate(ATTACH)]


def _fit(b, t):
    """Integer scales (b's, t's) that bring t's longer side to 0.25-0.7 of
    b's, or None past 4x."""
    r = max(t.shape[:2]) / max(b.shape[:2])
    kb, kt = (int(np.ceil(r / 0.7)), 1) if r > 0.7 else (1, max(1, int(0.45 / r))) if r < 0.25 else (1, 1)
    return None if max(kb, kt) > 4 else (kb, kt)


def _up(a, k):
    return np.repeat(np.repeat(a, k, 0), k, 1)


def _attach(a, anchor, t, rng):
    """`t` laid across the edge of `anchor`, a mask on the RGBA `a`: (canvas,
    where t shows, a placer for arrays the shape of `a`, one for `t`'s), or
    None. It goes on top three times in four (a hand in front of a sword's
    grip is the other quarter)."""
    ob = anchor
    edge = ob & ~np.pad(ob, 1)[2:, 1:-1] | ob & ~np.pad(ob, 1)[:-2, 1:-1] \
        | ob & ~np.pad(ob, 1)[1:-1, 2:] | ob & ~np.pad(ob, 1)[1:-1, :-2]
    ey, ex = np.argwhere(edge)[rng.integers(edge.sum())]
    h, w = t.shape[:2]
    ty, tx = ey - h // 2 + int(rng.integers(-h // 4, h // 4 + 1)), ex - w // 2 + int(rng.integers(-w // 4, w // 4 + 1))
    y0, x0 = min(0, ty), min(0, tx)
    H, W = max(a.shape[0], ty + h) - y0, max(a.shape[1], tx + w) - x0

    def put(y, x):
        return lambda z: np.pad(z, ((y, H - y - z.shape[0]), (x, W - x - z.shape[1])) + ((0, 0),) * (z.ndim - 2))
    pa, pt = put(-y0, -x0), put(ty - y0, tx - x0)
    inside, tm = pa(anchor), pt(t[..., 3] > 0)
    # it has to touch and has to stick out: wholly inside is a drawn detail, apart is two objects
    if not (tm & inside).any() or (tm & ~inside).sum() < 0.3 * tm.sum():
        return None
    show = tm if rng.random() < 0.75 else tm & ~pa(a[..., 3] > 0)
    canvas = pa(a)
    canvas[show] = pt(t)[show]
    return canvas, show, pa, pt


def unit(rng, split, more=0):
    """(RGBA, labels 1 = bearer, 2.. = items) of one top-level object with
    two children: a hat, a held weapon or a shield laid across a figure's
    edge. The owner's joins - a hat, hair or a held item parted from its
    bearer - were ~48 of the m2f2 and hard decks' wrongs; here the same
    failure has an exact label. The item's longer side is 0.25-0.7 of the
    bearer's by integer scales. `more` tries that many further items on the
    same bearer, each a child of its own (a sword, a shield and a hat)."""
    items, bearers = ATTACH[split]
    while True:
        b = objects_bank.sprite(bearers[rng.integers(len(bearers))][1])
        t = objects_bank.sprite(items[rng.integers(len(items))][1])
        if b is None or t is None or b[1].max() != 1 or min(b[0].shape[:2]) < 12:
            continue
        b, t = b[0], t[0][:, ::-1] if rng.random() < 0.5 else t[0]
        k = _fit(b, t)
        if k is None:
            continue
        b, t = _up(b, k[0]), _up(t, k[1])
        got = _attach(b, b[..., 3] > 0, t, rng)
        if got is None:
            continue
        canvas, show, pa, _ = got
        lab = np.where(show, 2, pa((b[..., 3] > 0).astype(np.int32)))
        for _ in range(more):
            t = objects_bank.sprite(items[rng.integers(len(items))][1])
            k = t is not None and _fit(b, t[0])
            # the bearer is drawn: an item that would need it larger is skipped
            got = k and k[0] == 1 and (lab == 1).any() and _attach(canvas, lab == 1, _up(t[0], k[1]), rng)
            if got:
                canvas, show, pa, _ = got
                lab = np.where(show, lab.max() + 1, pa(lab))
        # a later item may bury an earlier one
        if np.bincount(lab.ravel(), minlength=3)[1:].min() >= 16:
            return canvas, lab


def unit3(rng, split):
    """(RGBA, child labels, grandchild labels) of three levels: a `unit` that
    is itself the item of a larger bearer - a rider, lance in hand, on a
    mount. The owner asked for objects composing into objects (2026-10-07);
    the parent pointer takes any depth, so only the data was two levels. A
    grandchild never touches the outer bearer: a lance against the mount
    could be either's, and nothing in the picture would say whose."""
    from scipy import ndimage
    bearers = ATTACH[split][1]
    while True:
        t, tl = unit(rng, split, int(rng.integers(0, 2)))
        b = objects_bank.sprite(bearers[rng.integers(len(bearers))][1])
        if b is None or b[1].max() != 1 or min(b[0].shape[:2]) < 12:
            continue
        k = _fit(b[0], t)
        if k is None:
            continue
        b, t, tl = _up(b[0], k[0]), _up(t, k[1]), _up(tl, k[1])
        got = _attach(b, b[..., 3] > 0, t, rng)
        if got is None:
            continue
        canvas, show, pa, pt = got
        fine = np.where(show, pt(tl) + 1, pa((b[..., 3] > 0).astype(np.int32)))     # 1 the mount, 2 the rider, 3.. theirs
        if np.bincount(fine.ravel(), minlength=4)[1:].min() < 16 \
                or (ndimage.binary_dilation(fine >= 3, np.ones((3, 3))) & (fine == 1)).any():
            continue
        return canvas, np.minimum(fine, 2), fine


DEEP = 0.5      # the share of a training tree's units that are three levels


def tree_composite(rng, split, b=None, deep=0.0):
    """(RGB, [label images, top level first]) of 1-6 objects laid out by
    `compose`, at least one of them a `unit`. `compose` draws the same
    layout from the same rng, so it runs once per level and the label images
    line up. `deep` is the chance a unit is a `unit3`, and gives the others
    up to two more items; at 0 it draws nothing extra and the levels are
    two, so TREE_VAL stays the trees every run was scored on."""
    import copy
    from objects_bank import BACK, scene
    spr = objects_bank.SPR[split]
    if b is None:
        b = scene(BACK[split][rng.integers(len(BACK[split]))][1]) if rng.random() < 0.4 else None
    n = int(rng.choice([1, 2, 2, 3, 4, 6]))
    got, labs = [], []
    while len(got) < n:
        if not got or rng.random() < 0.5:
            if deep and rng.random() < deep:
                a, *lv = unit3(rng, split)
            else:
                a, lab = unit(rng, split, int(rng.integers(0, 3)) if deep else 0)
                lv = [lab, lab]
        else:
            s = objects_bank.sprite(spr[rng.integers(len(spr))][1])
            if s is None or s[1].max() != 1:
                continue
            a = s[0]
            lv = [(a[..., 3] > 0).astype(np.int32)] * 2
        got.append(a)
        labs.append([(lv[0] > 0).astype(np.int32), *lv[0 if deep else 1:]])
    # the finest level goes through `rng` itself, as it always has
    rs = [copy.deepcopy(rng) for _ in labs[0][:-1]] + [rng]
    out = [objects.compose(got, r, b, parts=[l[d] for l in labs], panel=0.15, hard=split == 0) for d, r in enumerate(rs)]
    return out[-1][0], [lab for _, lab in out]


def tree_masks(labs, txt=frozenset()):
    """(masks, classes, parents) of a tree from its label images, top level
    first: every top-level object (class 0, or 1 for the ids in `txt`, parent root) and, under a node
    with two or more children at the next level, each child (class 2, parent
    that node). A child goes to the node holding most of its pixels, and an
    only child is its parent over again, so its own children hang off that."""
    big = [_big(l) for l in labs]
    obj = [k for k in np.unique(big[0]) if k]
    ms, cs, ps = [big[0] == k for k in obj], [int(k in txt) for k in obj], [-1] * len(obj)
    at = {int(k): j for j, k in enumerate(obj)}
    for hi, lo in zip(big, big[1:]):
        up = {}
        for f in np.unique(lo):
            if f:
                v = np.bincount(hi[lo == f], minlength=hi.max() + 1)
                v[0] = 0
                if v.any():
                    up.setdefault(int(v.argmax()), []).append(int(f))
        nxt = {}
        for k in sorted(set(up) & set(at)):
            for f in up[k]:
                nxt[f] = at[k]
                if len(up[k]) >= 2:
                    nxt[f] = len(ms)
                    ms.append(lo == f)
                    cs.append(2)
                    ps.append(at[k])
        at = nxt
    return torch.from_numpy(np.stack(ms).astype(np.float32)), torch.tensor(cs), torch.tensor(ps)


TREE_P = 0.35       # the share of composites that are trees
TREE_VAL = []
if TREE:
    _vr = np.random.default_rng(10**9 + 1)
    for _ in range(8 if SMOKE else 200):
        TREE_VAL.append(tree_composite(_vr, 1))
    # three levels, held out the same way and scored beside the two-level set, which no deeper tree may move
    _vr = np.random.default_rng(10**9 + 2)
    TREE_VAL3 = [tree_composite(_vr, 1, deep=DEEP) for _ in range(8 if SMOKE else 200)]


def backdrop(rng):
    """A subject-free rectangle of a training real image, or None: the best
    of 64 random boxes that miss ToonOut's mask (dilated 2 px) by an
    integral image, from the first of 8 images that has one (46 of 200 do;
    they are mostly flat or gradient). 32 px is the least a layout tiles from
    without the tile repeat being the picture."""
    for _ in range(8):
        b = _backdrop(rng)
        if b is not None:
            return b


def _backdrop(rng):
    from scipy import ndimage
    k = int(rng.integers(N_REAL))
    a = bg.open_rgba(real_paths[int(REAL[k])])[..., :3]
    H, W = a.shape[:2]
    t = np.asarray(Image.fromarray(np.asarray(T[k])).resize((W, H), Image.NEAREST)) >= 128
    ii = np.pad(ndimage.binary_dilation(t, iterations=2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, area = None, 32 * 32 - 1
    for _ in range(64):
        y0, y1 = np.sort(rng.integers(0, H + 1, 2))
        x0, x1 = np.sort(rng.integers(0, W + 1, 2))
        if (y1 - y0) * (x1 - x0) > area and y1 - y0 >= 32 and x1 - x0 >= 32 \
                and ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0] == 0:
            best, area = a[y0:y1, x0:x1], (y1 - y0) * (x1 - x0)
    return best


def batch(step):
    rng = np.random.default_rng(step)
    xs, ms = [], []
    while len(xs) < (BATCH // 2 if CARDS else BATCH):
        b = backdrop(rng) if INIT and rng.random() < 1 / 3 else None
        if TREE and rng.random() < TREE_P:
            im, labs = tree_composite(rng, 0, b, 0.0 if NODIAL else DEEP)
            x, m = objects_bank.model_x(im, SIZE), tree_masks(labs)
        else:
            x, inst = composite(rng, 0, b)
            m = masks(inst)
        if m is not None and len(m[0]) <= QUERIES:
            xs.append(x)
            ms.append(m)
    if not INIT:
        return torch.stack(xs), ms, None, None, None, None
    # EoMT's step is four chunks of 2; real images get one of them
    ks = rng.integers(N_REAL, size=CHUNK if EOMT else BATCH)
    rx = torch.stack([objects_bank.model_x(real_paths[int(REAL[k])], SIZE) for k in ks])
    # the teacher's square mask stands for the native image: under --pix it is
    # placed where its image is, so the canvas around it is backdrop
    rt = torch.from_numpy(np.stack([objects_bank.pix_label(np.asarray(T[k]), SIZE, Image.open(real_paths[int(REAL[k])]).size[::-1],
                                                           Image.BILINEAR) if PIX else T[k] for k in ks]).astype(np.float32) / 255)[:, None]
    if not CARDS:
        return torch.stack(xs), ms, rx, rt, None, None
    cs = [card_sample(rng) for _ in range(BATCH)]
    return torch.stack(xs), ms, rx, rt, torch.stack([c for c, _ in cs]), [m for _, m in cs]


# --- the owner's graded cards --------------------------------------------------------------

def _right(where):
    return [(i, p) for i, p, a in db.execute(
        "SELECT c.image_id, i.clean_path,"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1)"
        " FROM image_facts c JOIN images i ON i.id = c.image_id"
        f" WHERE c.attr = 'obj:card' AND pad_json(c.value)->>'source' = 'student' AND {where}"
        f" AND i.state = 'live' AND {pg.gate_sql()} ORDER BY 1").fetchall()
        if a == "right"]


# the training decks' rights (islands' cuts and the model's own) are real
# images with exact instances - live and past the captioners' gate only, since
# the owner graded the suspects' `reject` tier as images that should not be
# there (2026-10-07): 316 of 2,194 rights then, so the held eighth shrinks too
# and a gated run is compared with an older one on the gated held cards; an eighth
# is held out to say whether the model reproduces a cut it never saw
RIGHT = _right("(pad_json(c.value)->>'deck' IN ('train', 'tiles') OR pad_json(c.value)->>'deck' LIKE 'hard%'"
               " OR pad_json(c.value)->>'deck' LIKE 'm2f%')") \
    if CARDS or LOAD else []
# graded wrongs whose right cut is plain from the wrong one, written by hand
# and checked by eye (`objects._dir() / "fixed"`), 14 of the m2f deck's 49:
# 7 splits as one piece (hair, a held sword, a leaf parted from the bearer)
# and 6629506 as its two panels, 2 montages cut per cell (`by_cell`), and 4
# MISSED sheets as `tiles` cut them - failures a right cannot teach, since
# no right holds such a piece to keep whole or a sheet past the queries
FIXED = objects._dir() / "fixed"
# a fix is a label when the owner's last answer is "right" (joined on the card,
# then graded: 48 of the m2f2 and hard decks, a figure's hat, hair or clothes
# parted from it) or came before the fix (written by hand after grading). A
# join answered wrong afterwards is still wrong: 11 were
_fix = {int(f.stem): f.stat().st_mtime for f in FIXED.glob("*.png")}
RIGHT += [(i, p) for i, p, a, at in db.execute(
    "SELECT i.id, i.clean_path, a.value, extract(epoch FROM a.at)::float8 FROM images i LEFT JOIN LATERAL"
    " (SELECT value, at FROM answers WHERE image_id = i.id AND task = 'f:obj' ORDER BY at DESC LIMIT 1) a ON true"
    f" WHERE i.id = ANY(?) AND i.state = 'live' AND {pg.gate_sql()} ORDER BY 1", (list(_fix),)).fetchall()
    if a != "right" and (at is None or at < _fix[i])] if CARDS or LOAD else []
# the pair cards (`objects.pair_answers`): which pieces of a join are parts,
# and which joins were two things. A fifth of their images is held out whole,
# top level too, beside the eighth: 146 images carry a part and an eighth of
# them is 18, too few to read a parent pointer on
PAIRS = objects.pair_answers(db) if CARDS or LOAD else {}
PAIR_HELD = {i for i in PAIRS if not i % 5}
# a smoke's handful starts with the pair cards, or it never walks their code
_sm = lambda rows, n: sorted(rows, key=lambda r: r[0] not in PAIRS)[:n] if SMOKE else rows
TRAIN_C = _sm([r for r in RIGHT if r[0] % 8 and r[0] not in PAIR_HELD], 8)
# cards5's cut on uniform unlabelled student images where three flips and
# turns agree with it - the inverse of --hard (`--pseudo=N`). Only the top
# level, and 0.4 of the plain crops (~11% of card samples): its uniform rate
# was 337/400, so agreement has to filter, and a pseudo label must not outvote
# an owner's
PSEUDO_DIR = Path("scratchpad/obj_pseudo")
PSEUDO_P = 0.4
PSEUDO = [tuple(r) for r in json.loads((PSEUDO_DIR / "rows.json").read_text())][:8 if SMOKE else None] \
    if EOMT and STEPS and not NOPSEUDO and (PSEUDO_DIR / "rows.json").exists() else []
# OCR boxes on the graded cards in label pixels (`probes/objects_text.py`):
# where the cards' lettering is, which the cut coloured as objects
_tf = objects._dir() / "text.json"
TEXTBOX = json.loads(_tf.read_text()) if _tf.exists() and (CARDS or LOAD) else {}
# its false hits, by eye over all 237 cards with text pieces (2026-10-05):
# 20 where whole sprites, panels or blobs fell inside a box - feet, sprite rows,
# flames, hearts, jars, a cactus. Dropped whole: their real lettering stays an object
TEXTBOX = {k: v for k, v in TEXTBOX.items() if int(k) not in {
    168140, 3174639, 3186221, 3196652, 3221216, 3222247, 3474171, 5753735, 5813187,
    6070225, 7122608, 7157536, 7415015, 7553225, 8158813, 8276093, 8545671, 9055625,
    11498611, 14311806}}
# the cards graded `merged`, labelled by the pair cards dealt on them
# (`objects.merged_card`): 265 grades that trained nothing, since a merge has
# no join to repair it. Held out by the same ids as the rights; like a fix it
# is the failure itself, so 4x. A hand fix of the same card outranks it
MERGED = {i: (p, bool(lossy)) for i, p, lossy in db.execute(
    "SELECT id, clean_path, was_lossy FROM images WHERE id = ANY(?) ORDER BY 1",
    ([i for i, rs in PAIRS.items() if i % 8 and i not in PAIR_HELD and i not in {r[0] for r in RIGHT}
      and any(k.startswith("merged") and rel in objects.PART + ("separate",) for k, rel in rs)],)).fetchall()
    if (objects._dir() / f"{i}.png").exists()} if CARDS else {}
# the join cards graded DONE (/label?q=objj): the owner's taps on the model's
# own proposal, both levels at once (`objects.join_card`). It outranks the
# pair-card label of the same image, which graded two of its sprites; held
# out by the same ids, and 4x like the merged cards it replaces. An image is
# several cards (`objects.crops`), and trains on the crops graded DONE
JOINED = {i: (p, ks) for i, p, ks in db.execute(
    "SELECT c.image_id, i.clean_path, array_agg(c.source) FROM image_facts c JOIN images i ON i.id = c.image_id"
    f" WHERE c.attr = ? AND i.state = 'live' AND {pg.gate_sql()} AND c.image_id % 8 <> 0 AND (SELECT a.value FROM answers a"
    "   WHERE a.image_id = c.image_id AND a.task = 'f:objj:' || c.source AND a.at >= c.at ORDER BY a.at DESC LIMIT 1) = 'right'"
    " GROUP BY 1, 2", (objects.CARD_J,)).fetchall()} if CARDS else {}
JOINED = {i: p for i, p in JOINED.items() if i not in PAIR_HELD and i not in {r[0] for r in RIGHT}}
MERGED = {i: v for i, v in MERGED.items() if i not in JOINED}
TRAIN_C += ([(i, p) for i, (p, _) in MERGED.items()] + [(i, p) for i, (p, _) in JOINED.items()]) * 4
# a fixed wrong is the failure itself, one in ~80 cards: drawn 4x as often
# a card with a graded part: 146 of ~2,000, and the only real image below the top level
PAIR_C = [r for r in TRAIN_C if any(rel in objects.PART for _, rel in PAIRS.get(r[0], ()))] if PAIRS_ON else []
PAIR_P = 0.3        # of the plain crops, so ~8% of card samples
TRAIN_C += [r for r in TRAIN_C if (FIXED / f"{r[0]}.png").exists()] * 3
# --long: only the held cards past objects.LONG, fix 1's yardstick in a fifth of the decode time
_long = lambda i: len(objects.windows(Image.open(objects.refs(i)[0]).size[::-1])) > 1
HELD_C = _sm([r for r in RIGHT if (not r[0] % 8 or r[0] in PAIR_HELD) and ("--long" not in sys.argv or _long(r[0]))], 4)
# held cards whose label no candidate model cut: m2f2, hard and tiles were
# dealt as cards2 cut them, so a right there is cards2's own output and its
# 133/170 against cards3's 117 measured the label - 81 vs 80 on the rest
FAIR_C = {i for i, d in db.execute(
    "SELECT image_id, pad_json(value)->>'deck' FROM image_facts WHERE attr = 'obj:card' AND image_id = ANY(?)",
    ([i for i, _ in HELD_C],)).fetchall() if d in ("train", "m2f")} if HELD_C else set()
# the held cards' other right cuts (`objects.keep_rights`): a cut matching any
# of them is right by the owner's answer. Gold alone still picks checkpoints -
# the 50 kept so far are one model's cuts, and crediting them would favour it
# until each challenger's misses are dealt too (--deal-held)
N_ALT = objects.keep_rights(db) if HELD_C else 0
LOSSY_C = {i for i, in db.execute("SELECT id FROM images WHERE id = ANY(?) AND was_lossy",
                                   ([i for i, _ in HELD_C],)).fetchall()} if HELD_C else set()


def text_of(i, lab):
    """(`lab` without its text pieces, text instances): a piece is text when
    half its pixels lie inside the card's OCR boxes, and the text pieces of
    one box are one instance. Lettering drawn on a sprite (a shirt's logo) is
    under half of that sprite, so the sprite keeps it whole - the instance
    decides, never the pixel, so no sprite gets a hole (entry 126)."""
    polys = TEXTBOX.get(str(i))
    if not polys:
        return lab, np.zeros_like(lab)
    from PIL import ImageDraw
    bx = Image.new("I", (lab.shape[1], lab.shape[0]))
    for k, b in enumerate(polys, 1):
        ImageDraw.Draw(bx).polygon([tuple(p) for p in b], fill=k)
    bx = np.asarray(bx).astype(np.int64)
    n, nb = int(lab.max()) + 1, len(polys) + 1
    hit = np.bincount((lab * nb + bx).ravel(), minlength=n * nb).reshape(n, nb)
    txt = hit[:, 1:].sum(1) * 2 >= np.maximum(hit.sum(1), 1)
    txt[0] = False
    box = hit[:, 1:].argmax(1) + 1
    return np.where(txt[lab], 0, lab), np.where(txt[lab], box[lab], 0)


@functools.cache
def held_refs(i):
    """The held card's right cuts, its own first, text pieces left out."""
    return [text_of(i, levels(i, f)[0] if k == 0 else np.asarray(Image.open(f)).astype(np.int32))[0]
            for k, f in enumerate(objects.refs(i))]


def levels(i, f):
    """(top level, parts) of the label file `f`, as the pair cards corrected it."""
    return objects.pair_levels(i, np.asarray(Image.open(f)).astype(np.int32), PAIRS.get(i, ()))


@functools.cache
def card(i, path):
    """(RGBA, label, text instances, parts) on the native grid: an upscaled file
    goes down by its exact scale, so every crop and layout below is whole
    pixels. The label holds no text: laid on a sheet or cut out, a card's
    lettering is backdrop, and only a crop keeps it as text."""
    from pad import features
    a = bg.open_rgba(path)
    f = FIXED / f"{i}.png"
    f = f if f.exists() else PSEUDO_DIR / f"{i}.png" if (PSEUDO_DIR / f"{i}.png").exists() else objects._dir() / f"{i}.png"
    k, box = features.pixel_scale(a), (slice(None), slice(None))
    if i in JOINED or i in MERGED:
        a, lab, fine = objects.join_card(i, a, JOINED[i][1]) if i in JOINED else objects.merged_card(
            i, a, np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32), PAIRS[i], MERGED[i][1])
        # only the graded sprites and the ground between them: the rest of the sheet is ungraded
        ys, xs = np.nonzero(lab[::k, ::k])
        if len(ys):     # a crop answered DONE with every piece marked bad has none
            box = (slice(max(ys.min() - 4, 0), ys.max() + 5), slice(max(xs.min() - 4, 0), xs.max() + 5))
    else:
        lab, fine = levels(i, f)
    lab, tl = text_of(i, lab)
    return a[::k, ::k][box], lab[::k, ::k][box], tl[::k, ::k][box], np.where(lab > 0, fine, 0)[::k, ::k][box]


def card_sample(rng):
    """(model input, labels) built from a right card. The 61 wrongs of the
    training deck were ~25 panels, tiles, frames and screenshots kept as one
    subject and ~20 touching neighbours blobbed, so beside a plain grid-aligned
    crop the cards are laid out as a sheet of cards - each card's own backdrop
    now a tile that is backdrop, with `compose`'s panels round some - and their
    pieces are cut out and laid touching on a real backdrop. Colour moves
    only by channel order and inversion, which keep the palette a palette."""
    while True:
        r, txt, fine = rng.random(), set(), None
        if r < 0.1:
            im, inst = closeup(rng)
        elif r < 0.38:
            rows = PAIR_C if PAIR_C and rng.random() < PAIR_P else PSEUDO if PSEUDO and rng.random() < PSEUDO_P else TRAIN_C
            a, lab, tl, fl = card(*rows[rng.integers(len(rows))])
            H, W = lab.shape
            h, w = (int(rng.integers(max(8, s * 2 // 5), s + 1)) if rng.random() < 0.7 else s for s in (H, W))
            y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            b = backdrop(rng) if rng.random() < 0.3 else None
            # the crop's text is laid by the margin below, so the geometry stays put
            kw = dict(hard=not tl[y:y + h, x:x + w].any())
            if rows is PAIR_C:
                # the same layout from the same draws, once per level (`tree_composite`)
                import copy
                fine = objects.compose([a[y:y + h, x:x + w]], copy.deepcopy(rng), b,
                                       parts=[objects._renumber(fl[y:y + h, x:x + w])], **kw)[1]
            im, inst = objects.compose([a[y:y + h, x:x + w]], rng, b, parts=[objects._renumber(lab[y:y + h, x:x + w])], **kw)
            t = tl[y:y + h, x:x + w]
            if t.any():
                # one sprite is laid at its margin unscaled, so the crop's text sits there too
                t = np.pad(t, (inst.shape[0] - h) // 2)
                top = inst.max()
                inst = np.where(t > 0, t + top, inst)
                txt = {int(k) + top for k in np.unique(t) if k}
        elif r < 0.7:
            got = [card(*SMALL[j]) for j in style(rng, len(SMALL), NB_SMALL, int(rng.choice([2, 3, 4, 4, 6, 9])))]
            im, inst = objects.compose([g[0] for g in got], rng, backdrop(rng) if rng.random() < 0.3 else None,
                                       parts=[g[1] for g in got], panel=0.3, sheet=0.3, hard=True)
        else:
            from scipy import ndimage
            spr = []
            for j in style(rng, len(TRAIN_C), NB_TRAIN, int(rng.integers(1, 4))):
                a, lab, *_ = card(*TRAIN_C[j])
                for k, sl in enumerate(ndimage.find_objects(lab), 1):
                    if sl is not None and max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) <= 256:
                        s = a[sl].copy()
                        s[..., 3] = np.where(lab[sl] == k, s[..., 3], 0)
                        spr.append(s)
            if not spr:
                continue
            spr = [spr[j] for j in rng.permutation(len(spr))[:int(rng.integers(2, 10))]]
            im, inst = objects.compose(spr, rng, backdrop(rng) if rng.random() < 0.6 else None, panel=0.15, sheet=0.3, hard=True)
        if fine is None and rng.random() < TEXT_P:
            im, inst, more = lettering(rng, im, inst)
            txt |= more
        if not inst.any() or inst.max() > QUERIES or max(inst.shape) > 2048:
            continue
        x = np.asarray(im)[..., rng.permutation(3)]
        if rng.random() < 0.1:
            x = 255 - x
        m = masks(inst, txt) if fine is None or fine.shape != inst.shape else tree_masks([inst, fine], txt)
        if m is not None:
            return objects_bank.model_x(Image.fromarray(np.ascontiguousarray(x)), SIZE), m


# a sheet of cards is laid out from the ones a sheet can hold
SMALL = [r for r in TRAIN_C if max(card(*r)[1].shape) <= 256] if CARDS else []
# objects that share a sheet share a style (`objects_bank.neighbours`): of
# ~700 cards a card's 8 nearest are the closest the deck holds
NB_TRAIN = objects_bank.neighbours([i for i, _ in TRAIN_C], 8) if CARDS and not SMOKE else None
NB_SMALL = objects_bank.neighbours([i for i, _ in SMALL], 8) if CARDS and not SMOKE else None


TEXT_P = 0.3     # card samples given pixel-font lettering
FONTS = sorted((objects._dir() / "fonts").glob("*.ttf"))     # OFL pixel fonts from google/fonts
WORDS = ["HP", "MP", "LV", "EXP", "Idle", "Walk", "Run", "Jump", "Attack", "Hurt", "Dead", "Climb",
         "GAME OVER", "PRESS START", "SCORE", "LEVEL", "Frame", "Sprite sheet", "by", "Credits",
         "Items", "Weapons", "Tiles", "Enemies", "Boss", "v1.0", "Free", "x2", "NEW!"]


def lettering(rng, im, inst):
    """(image, labels, text ids): 1-3 lines in a pixel font at an integer
    scale. On the backdrop a line is one text instance; one in four is drawn
    inside a sprite and stays that sprite's (a shirt's logo, the robot's
    "R"), so the class is learnt from where letters stand as well as from
    their shapes."""
    from PIL import ImageDraw, ImageFont
    rgb, inst, txt = np.asarray(im.convert("RGB")).copy(), inst.copy(), set()
    H, W = inst.shape
    for _ in range(int(rng.integers(1, 4))):
        s = (str(rng.choice(WORDS)) if rng.random() < 0.5 else
             "".join(rng.choice(list(string.ascii_letters + string.digits + "    .:!?-@"), int(rng.integers(2, 16)))))
        s = s.upper() if rng.random() < 0.3 else s
        f = ImageFont.truetype(str(FONTS[rng.integers(len(FONTS))]), int(rng.choice([8, 8, 10, 12, 16, 24])))
        l, t, r_, b = f.getbbox(s)
        if r_ <= l or b <= t:
            continue
        g = Image.new("1", (r_, b))
        d = ImageDraw.Draw(g)
        d.fontmode = "1"     # no antialiasing: letters made of whole pixels
        d.text((0, 0), s, font=f, fill=1)
        k = int(rng.choice([1, 1, 2, 3]))
        g = np.asarray(g)[t:, l:].repeat(k, 0).repeat(k, 1)
        h, w = g.shape
        if not g.any() or h >= H or w >= W:
            continue
        logo = rng.random() < 0.25 and inst.any()
        for _ in range(20):
            y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            u = inst[y:y + h, x:x + w][g]
            if (u.min() > 0 and (u == u[0]).all()) if logo else not inst[y:y + h, x:x + w].any():
                break
        else:
            continue
        c = rng.integers(0, 256, 3)
        if abs(c.mean() - rgb[y:y + h, x:x + w].mean()) < 64:
            c = 255 - c       # letters nobody could read are not text to anyone
        rgb[y:y + h, x:x + w][g] = c
        if not logo:
            top = inst.max() + 1
            inst[y:y + h, x:x + w][g] = top
            txt.add(int(top))
    return Image.fromarray(rgb), inst, txt


def style(rng, n, nb, k):
    """`k` row indices of `n`: mostly one row and its style neighbours."""
    j = int(rng.integers(n))
    pool = [j] + [int(c) for c in nb[j] if c >= 0] if nb is not None and rng.random() < objects_bank.STYLE else []
    return [pool[rng.integers(len(pool))] if pool else int(rng.integers(n)) for _ in range(k)]


def closeup(rng):
    """(RGB, labels) of one alpha sprite crossing the frame on a backdrop
    that hugs it. 8 of the m2f deck's 49 wrongs were full-bleed close-ups -
    a portrait, a dragon's head, a reindeer - whose flat or striped backdrop
    was coloured with the subject: no training layout ever put a sprite
    against the frame, so a backdrop round a frame-filling subject was never
    backdrop. The crop cuts the sprite on some sides and leaves backdrop on
    others, and the sprite stays one object however the crop parts it."""
    spr = objects_bank.SPR[0]
    while True:
        s = objects_bank.sprite(spr[rng.integers(len(spr))][1])
        if s is None or s[1].max() != 1 or min(s[0].shape[:2]) < 16:
            continue
        a = s[0]
        H, W = a.shape[:2]
        p = [int(rng.integers(0, max(1, d // 4) + 1)) for d in (H, H, W, W)]
        a = np.pad(a, ((p[0], p[1]), (p[2], p[3]), (0, 0)))
        H, W = a.shape[:2]
        h, w = (int(rng.integers(d * 11 // 20, d + 1)) for d in (H, W))
        y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        a = a[y:y + h, x:x + w]
        on = a[..., 3] > 0
        if on.mean() < 0.3:
            continue
        b = backdrop(rng) if rng.random() < 0.3 else None
        if b is not None:
            rgb = np.tile(b, (-(-h // b.shape[0]), -(-w // b.shape[1]), 1))[:h, :w].astype(np.float32)
        elif rng.random() < 0.5:
            # two-colour patterns: the m2f2 and hard decks' MASK cards stood on a
            # checkerboard (391555), polka rows (12724911), a diagonal split
            # (11498611) and a dithered gradient (12491054)
            yy, xx = np.mgrid[:h, :w]
            c = rng.integers(0, 256, (2, 3))
            n = int(rng.integers(2, max(3, min(h, w) // 4)))
            kind = rng.integers(4)
            idx = ((yy // n + xx // n) % 2 if kind == 0 else
                   (yy % (2 * n) - n) ** 2 + (xx % (2 * n) - n) ** 2 < (0.6 * n) ** 2 if kind == 1 else
                   xx / w + (yy / h if rng.random() < 0.5 else 1 - yy / h) > rng.uniform(0.6, 1.4) if kind == 2 else
                   yy * 16 / h > np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])[yy % 4, xx % 4])
            rgb = c[idx.astype(int)].astype(np.float32)
        else:
            c = rng.integers(0, 256, (int(rng.choice([1, 2, 6])), 3))
            # flat, two halves (the reindeer's green over red) or bands (the portrait's stripes)
            rows = np.arange(h) * len(c) // h if rng.random() < 0.5 else \
                (np.arange(h) // int(rng.integers(1, max(2, h // 6)))) % len(c)
            rgb = c[rows][:, None].repeat(w, 1).astype(np.float32)
        al = a[..., 3:] / 255.0
        rgb = rgb * (1 - al) + a[..., :3] * al
        return Image.fromarray(rgb.astype(np.uint8)), objects.pieces(on).clip(max=1).astype(np.int32)


def val_cards(model):
    """Held-out rights the model's own cut, and the student's subject parted
    by it, reproduce - their text pieces left out, since text is not an
    object - and (text instances the cut colours as an object, all of them):
    entry 126's yardstick, a covered half counting as coloured."""
    own = fl = tx = tn = fair = jn = sn = sf = alt = 0
    ph = pt = fh = ft = 0       # pieces found on multi-piece cards, all and fair
    per, per_thr = {}, {}
    for i, path in HELD_C:
        fixed = objects._fixed(i).exists()
        f = objects._fixed(i) if fixed else objects._dir() / f"{i}.png"
        stored, tl = text_of(i, levels(i, f)[0])
        x = objects_bank.model_x(path, SIZE)[None]
        (p, ml), = predict(model, x)
        fg, = student_fg(x, [stored.shape])
        inst = instances(p, ml, stored.shape)
        ok = objects.match(inst, stored)
        own, fair, jn = own + ok, fair + ok * (i in FAIR_C), jn + ok * fixed
        a = ok or any(objects.match(inst, r) for r in held_refs(i)[1:])
        alt += a
        per[i] = [int(ok), int(a)]      # (its own cut, any right cut): held_cmp.py --any reads the second
        per[i] += [objects.parted(inst, stored), objects.parted(stored, inst)]     # objects cut apart, pieces merging two
        h, t = objects.found(inst, stored)
        if t >= 2:
            ph, pt, fh, ft = ph + h, pt + t, fh + h * (i in FAIR_C), ft + t * (i in FAIR_C)
        if LOAD:   # the keep threshold was set on Swin; EoMT's class head is calibrated by its own loss weights
            for thr in (0.3, 0.7):
                per_thr.setdefault(thr, {})[i] = int(objects.match(instances(p, ml, stored.shape, thr), stored))
        fl += objects.match(fill(fg, p, ml), stored)
        s = objects.match(snap(inst, path), stored) if i not in LOSSY_C else ok
        sn, sf = sn + s, sf + s * (i in FAIR_C)
        for k in np.unique(tl)[1:]:
            tx += (inst[tl == k] > 0).mean() >= 0.5
            tn += 1
    # per card on every run, so two recipes are compared paired (probes/held_cmp.py): 101 cards alone carry a 4.4-card SD
    (OUT / "held_cards.json").write_text(json.dumps({"per": per, "fair": sorted(FAIR_C), "thr": per_thr}))
    if LOAD:
        print("held cards by keep threshold:", {t: f"{sum(v.values())}/{len(v)} (fair {sum(v.get(i, 0) for i in FAIR_C)})"
                                                for t, v in per_thr.items()}, flush=True)
    return own, fl, int(tx), tn, int(fair), int(jn), int(sn), int(sf), ph, pt, fh, ft, int(alt)


def snap(lab, path):
    """`lab` with each 4-connected region of one exact colour given its
    majority label: pixel art's edges are colour edges, and the cut's come
    up from 160 px by bilinear. Lossless files only - JPEG noise makes every
    pixel its own region."""
    from skimage.measure import label
    a = np.asarray(Image.open(path).convert("RGBA")).astype(np.int64)
    if a.shape[:2] != lab.shape:
        return lab
    c = ((a[..., 0] << 24) | (a[..., 1] << 16) | (a[..., 2] << 8) | a[..., 3])
    reg = label(c + 1, background=0, connectivity=1)
    n, k = reg.max() + 1, lab.max() + 1
    vote = np.bincount((reg * k + lab).ravel(), minlength=n * k).reshape(n, k)
    return vote.argmax(1)[reg].astype(lab.dtype)


def val_tree(model, val=None):
    """On TREE_VAL's held-out trees, or `val`'s: (top-level cuts right, parent pointers
    right of the nodes some query found, of the children alone, nodes found).
    Nodes and kept queries (class not no-object) are paired one-to-one by
    IoU (linear_sum_assignment, as training's matcher pairs them), and a
    node is found when its pair's IoU is at least 0.5; a child's pointer is
    right when it names its parent's query, an object's when it names root.
    Pointers choose among kept queries and root, as a decode would. A
    best-IoU argmax per node read 0.55-0.62 against a train CE of 0.1-0.2: a
    unit whose bearer fills most of it gave bearer and unit the same query,
    and a pointer to itself is impossible (the head's diagonal is -inf)."""
    top = right = n = cr = cn = found = total = 0
    cright = ccr = rn = rr = 0
    for im, labs in TREE_VAL if val is None else val:
        cl = labs[0]
        x = objects_bank.model_x(im, SIZE)[None].to(dev)
        with torch.no_grad(), torch.autocast(**amp):
            o = model(pixel_values=x)
            pl = model.parent_head(o.last_hidden_state[:, :QUERIES])[0].float().cpu()
        sm = o.class_queries_logits.float().softmax(-1)[0]
        kept = (sm.argmax(-1) != LABELS).cpu()
        pl[:, :QUERIES][:, ~kept] = float("-inf")
        ptr = pl.argmax(-1)
        top += objects.match(instances(sm[:, 0], o.masks_queries_logits[0].float(), cl.shape), cl)
        ms, cs, ps = tree_masks(labs)
        pm = F.interpolate(o.masks_queries_logits.float(), size=(SIZE, SIZE), mode="bilinear")[0].cpu() > 0
        inter = torch.einsum("qhw,thw->qt", pm.float(), ms)
        iou = inter / (pm.sum((1, 2))[:, None] + ms.sum((1, 2))[None] - inter).clamp(min=1)
        iou[~kept] = -1
        from scipy.optimize import linear_sum_assignment
        qi, ti = linear_sum_assignment(-iou.numpy())
        q = torch.full((len(ms),), -1, dtype=torch.long)
        best = torch.full((len(ms),), -1.0)
        q[ti], best[ti] = torch.as_tensor(qi), iou[qi, ti]
        # the parent from the masks alone: the smallest kept mask, larger than
        # the node's, holding at least 0.8 of it - root when none does. No head,
        # so it is the yardstick for whether the learned pointer adds anything
        kq = kept.nonzero()[:, 0]
        km = pm[kq].float().flatten(1)
        area = km.sum(1)
        inter_k = km @ km.t()
        hold = inter_k / area[:, None].clamp(min=1)        # [a, b]: share of a inside b
        same = inter_k / (area[:, None] + area[None] - inter_k).clamp(min=1) >= 0.8
        # a near-copy of the node is not its parent: the first try, without
        # `same`, read 0.045, since kept queries carry duplicates a hair larger
        ok_p = (hold >= 0.8) & (area[None] > area[:, None]) & ~same
        cptr = torch.full((QUERIES,), QUERIES, dtype=torch.long)
        for a in range(len(kq)):
            if ok_p[a].any():
                cptr[kq[a]] = kq[torch.where(ok_p[a], area, float("inf")).argmin()]
        total += len(ms)
        for t in range(len(ms)):
            if best[t] < 0.5:
                continue
            found += 1
            want = QUERIES if ps[t] < 0 else int(q[ps[t]]) if best[ps[t]] >= 0.5 else None
            if want is None:
                continue
            ok = int(ptr[q[t]]) == want
            # by mask, not by query: kept queries carry duplicates of a
            # parent, and the smallest container need not be the one the
            # matcher paired - query identity read 0.097 for that alone
            c = int(cptr[q[t]])
            cok = c == QUERIES if ps[t] < 0 else c < QUERIES and iou[c, ps[t]] >= 0.5
            right, n, cright = right + ok, n + 1, cright + cok
            if ps[t] >= 0:
                cr, cn, ccr = cr + ok, cn + 1, ccr + cok
            else:
                rn, rr = rn + 1, rr + cok
    return (top, right / max(n, 1), cr / max(cn, 1), found / max(total, 1), cright / max(n, 1), ccr / max(cn, 1),
            rr / max(rn, 1))


# held images with a graded part, as two-level trees `val_tree` reads
def _pair_val(i):
    top, fine = levels(i, objects.refs(i)[0])
    top = text_of(i, top)[0]
    return [top, np.where(top > 0, fine, 0)]


PAIR_VAL = [(path, _pair_val(i)) for i, path in HELD_C if any(rel in objects.PART for _, rel in PAIRS.get(i, ()))]


def val_pairs(model):
    """The pair cards on held images: per answer, (pairs whose two pieces the
    top-level cut puts in one object, pairs) - a part or a `same` belongs in
    one, a `separate` in two - and, with a parent head, `val_tree` on the
    held images whose join holds a graded part. Per pair to held_pairs.json,
    so two runs are compared on the same pairs."""
    got, per = {}, {}
    for i, path in HELD_C:
        if i not in PAIRS:
            continue
        (p, ml), = predict(model, objects_bank.model_x(path, SIZE)[None])
        for key, rel in PAIRS[i]:
            pm = np.asarray(Image.open(objects.pair_path(i, key)))
            inst = instances(p, ml, pm.shape)
            la, lb = (int(np.bincount(inst[pm == k]).argmax()) if (pm == k).any() else 0 for k in (1, 2))
            g = "part" if rel in objects.PART else rel
            per[f"{i}:{key}"] = [g, int(la == lb and la > 0)]
            got[g] = [got.get(g, [0, 0])[0] + per[f"{i}:{key}"][1], got.get(g, [0, 0])[1] + 1]
    (OUT / "held_pairs.json").write_text(json.dumps(per))
    s = "pairs in one object: " + ", ".join(f"{g} {k}/{n}" for g, (k, n) in sorted(got.items()))
    if TREE and PAIR_VAL:
        t = val_tree(model, PAIR_VAL)
        s += (f" | real parts on {len(PAIR_VAL)} held images: top level {t[0]}, parent right {t[1]:.3f}"
              f" (children {t[2]:.3f}), nodes found {t[3]:.3f}; by containment {t[4]:.3f} (children {t[5]:.3f})")
    return s


def union_loss(o, t):
    """BCE + dice of the instances' union against the real mask: no query may
    claim backdrop, and together they must cover the subject."""
    # anything but no-object: ToonOut's subject takes lettering in with the art
    # - and not a part, which lies inside an object and need not cover anything
    sm = o.class_queries_logits.float().softmax(-1)
    p = sm[..., 0] + sm[..., 1]
    m = o.masks_queries_logits.float().sigmoid()
    u = 1 - torch.exp(torch.log1p(-(p[..., None, None] * m).clamp(max=1 - 1e-6)).sum(1))
    t = F.interpolate(t, size=u.shape[-2:], mode="area")[:, 0]
    u = u.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(u, t)
    dice = 1 - (2 * (u * t).sum((1, 2)) + 1) / (u.sum((1, 2)) + t.sum((1, 2)) + 1)
    over = F.relu((p[..., None, None] * m).sum(1) - 1).mean() if OVERLAP else 0
    return bce + dice.mean() + OVERLAP * over


# --- decode -----------------------------------------------------------------------

def predict(model, xs, full=False):
    """(object probability per query, mask logits per query at 128) per image;
    `full` is every class's probability, for a decode that reads parts and text."""
    if EOMT:    # RoPE reads any size, but the prefix tokens' reshape is set at init to 640's 40x40
        model.grid_size = (xs.shape[-2] // 16, xs.shape[-1] // 16)
    with torch.no_grad(), torch.autocast(**amp):
        o = model(pixel_values=xs.to(dev))
    p = o.class_queries_logits.float().softmax(-1)
    return list(zip(p if full else p[..., 0], o.masks_queries_logits.float()))


def _crop(m, size, native):
    """(`m`'s window over the image `pix_x` placed for a `native` image, the
    input-sized grid that window stands for); the whole of `m` without --pix."""
    if not PIX:
        return m, (size, size)
    y0, x0, oh, ow = objects_bank.place(*native, size)
    f = m.shape[-1] / size
    ys = slice(int(y0 * f), max(int(y0 * f) + 1, int(np.ceil((y0 + oh) * f))))
    xs = slice(int(x0 * f), max(int(x0 * f) + 1, int(np.ceil((x0 + ow) * f))))
    return m[..., ys, xs], (oh, ow)


def _grid(m, shape, size=SIZE, native=None):
    """Kept masks on `shape`, capped at SIZE per axis, and the index arrays that
    take a label from that grid up to `shape` (NEAREST). Every kept query at a
    big sheet's native size was one 5.6 GB tensor at 200 queries, which OOMed
    cards4's --deck; past SIZE the area resize only repeated pixels anyway.
    `native` is the image's own shape when `shape` is another grid for it."""
    m, up = _crop(m, size, native or shape)
    g = (min(shape[0], up[0]), min(shape[1], up[1]))
    m = F.interpolate(F.interpolate(m[None], size=up, mode="bilinear"), size=g, mode="area")[0]
    return m, np.ix_(np.arange(shape[0]) * g[0] // shape[0], np.arange(shape[1]) * g[1] // shape[1])


def instances(p, ml, shape, thr=0.5, size=SIZE, native=None):
    """The model's own cut on the native grid: queries scored as Mask2Former's
    instance post-process does (class prob x mean mask prob inside the mask),
    each pixel to the kept query that claims it most."""
    m = ml.sigmoid()
    s = p * ((m * (m > 0.5)).sum((1, 2)) / (m > 0.5).sum((1, 2)).clamp(min=1))
    keep = s >= thr
    lab = np.zeros(shape, np.int32)
    if not keep.any():
        return lab
    # bilinear up to the input as bg.student does, then area to the grid
    m, up = _grid(m[keep], shape, size, native)
    w = m * s[keep][:, None, None]
    best = w.argmax(0)
    on = m.gather(0, best[None])[0] >= 0.5
    lab = np.where(on.cpu().numpy(), best.cpu().numpy() + 1, 0)
    return objects._renumber(lab[up])


def finest(sm, ml, shape, thr=0.5, size=SIZE, native=None, part=0.5):
    """The cut dealt for joining (`--propose`): each pixel of an object or of
    text to the part that claims it most, kept at `part` - the finest level
    the queries hold, since a tap joins two pieces and nothing on the card
    parts one. A part is keyed with the object under it, so a part mask laid
    across two objects is still two pieces, and it colours nothing the top
    level left dark: unmatched queries are free to be parts (`_labels`), and
    one of them claimed the whole backdrop on most of the 30 cards previewed."""
    m = ml.sigmoid()
    q = (m * (m > 0.5)).sum((1, 2)) / (m > 0.5).sum((1, 2)).clamp(min=1)
    lv = []
    for cls, t in (([0, 1], thr), ([2], part))[:LABELS - 1]:
        s = sm[:, cls].sum(-1) * q
        keep = s >= t
        if not keep.any():
            lv.append(np.zeros(shape, np.int64))
            continue
        g, up = _grid(m[keep], shape, size, native)
        best = (g * s[keep][:, None, None]).argmax(0)
        on = g.gather(0, best[None])[0] >= 0.5
        lv.append(np.where(on.cpu().numpy(), best.cpu().numpy() + 1, 0)[up].astype(np.int64))
    key = lv[0] * (lv[-1].max() + 1) + lv[-1] * (len(lv) > 1) * (lv[0] > 0)
    return (np.unique(key, return_inverse=True)[1].reshape(shape) + (key.min() > 0)).astype(np.int32)


def tidy(lab, path, lossy=False, least=0.05):
    """A proposal cut for the card: snapped to the file's colour regions
    (`snap`, lossless only), then each label parted where its pixels lie more
    than 2 px apart - a query holding two sprites of a sheet is the merge a
    join cannot undo, and backdrop between them is all that says so. Only a
    fragment of `least` of the label's largest (and 16 px) is its own piece:
    every one split off was 1,855 pieces on one sheet, 197 at the held cards' p90."""
    from scipy import ndimage
    if not lossy:
        lab = snap(lab, path)
    out, n, eight = np.zeros_like(lab), 0, np.ones((3, 3), bool)
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        m = np.pad(lab[sl] == k, 1)
        cc, c = ndimage.label(ndimage.binary_dilation(m, eight), eight)
        cc = (cc * m)[1:-1, 1:-1]
        size = np.bincount(cc.ravel(), minlength=c + 1)
        size[0] = 0
        own = size >= max(16, least * size.max())
        to = np.where(own, np.arange(c + 1), size.argmax())
        out[sl] = np.where(cc > 0, to[cc] + n, out[sl])
        n += c
    return objects._renumber(out)


def fill(fg, p, ml, thr=0.5):
    """The student's subject, each pixel to the kept query that claims it most:
    the outline is the one f:fg measured (real IoU 0.941 against the model's
    own 0.841 at step 4,000), and only the parting is the model's."""
    m = ml.sigmoid()
    s = p * ((m * (m > 0.5)).sum((1, 2)) / (m > 0.5).sum((1, 2)).clamp(min=1))
    keep = s >= thr
    if not keep.any():
        return objects.pieces(fg, bridge=None)
    m, up = _grid(m[keep], fg.shape)
    best = (m * s[keep][:, None, None]).argmax(0).cpu().numpy()[up]
    return objects._renumber(np.where(fg, best + 1, 0))


def split(stored, inst, share=0.2, inside=0.6):
    """`stored` pieces, each parted where two or more of `inst`'s objects hold
    `share` of it and lie mostly inside it: the model only parts, so the
    student's subject, which f:fg measured, stays the subject (as SAM 3's
    split did, § 14he)."""
    from scipy import ndimage
    out, n = np.zeros_like(stored), 0
    for k in range(1, stored.max() + 1):
        P = stored == k
        ks = [j for j in np.unique(inst[P]) if j and (inst[P] == j).sum() >= share * P.sum()
              and (inst[P] == j).sum() >= inside * (inst == j).sum()]
        if len(ks) < 2:
            n += 1
            out[P] = n
            continue
        held = np.where(P & np.isin(inst, ks), inst, 0)
        iy, ix = ndimage.distance_transform_edt(held == 0, return_indices=True)[1]
        for j in ks:
            n += 1
            out[P & (held[iy, ix] == j)] = n
    return objects._renumber(out)


def zoom(model, path, stored, share=SHARE, least=64):
    """`stored` with each piece parted by the model run on that piece alone,
    its box enlarged to the input: on a sheet the whole image at 512 leaves a
    sprite a few px, and the model merged or dropped them (step 4,000 broke
    ~10 sheet rights), while on one piece it sees one object. A piece under
    `least` px is left alone."""
    from scipy import ndimage
    im = Image.open(path).convert("RGB")
    H, W = stored.shape
    if im.size != (W, H):           # the stored cut is on the native grid; a capped file is not
        im = im.resize((W, H), Image.NEAREST)
    jobs = []
    for k, sl in enumerate(ndimage.find_objects(stored), 1):
        if sl is None or (stored[sl] == k).sum() < least:
            continue
        y0, y1 = max(0, sl[0].start - 4), min(H, sl[0].stop + 4)
        x0, x1 = max(0, sl[1].start - 4), min(W, sl[1].stop + 4)
        jobs.append((k, y0, y1, x0, x1))
    out, n = np.zeros_like(stored), 0
    parted = {}
    for c in range(0, len(jobs), 16):
        chunk = jobs[c:c + 16]
        xs = torch.stack([objects_bank.model_x(im.crop((x0, y0, x1, y1)), SIZE) for _, y0, y1, x0, x1 in chunk])
        for (k, y0, y1, x0, x1), (p, ml) in zip(chunk, predict(model, xs)):
            inst = instances(p, ml, (y1 - y0, x1 - x0))
            sub = split((stored[y0:y1, x0:x1] == k).astype(np.int32), inst, share)
            if sub.max() >= 2:
                parted[k] = (y0, y1, x0, x1, sub)
    for k in range(1, stored.max() + 1):
        if k in parted:
            y0, y1, x0, x1, sub = parted[k]
            for j in range(1, sub.max() + 1):
                n += 1
                out[y0:y1, x0:x1][sub == j] = n
        else:
            n += 1
            out[stored == k] = n
    return objects._renumber(out)


def student_fg(xs, shapes):
    if SIZE != 512:     # the student was trained at 512; model_x's resize is bilinear too
        xs = F.interpolate(xs, size=(512, 512), mode="bilinear", antialias=True)
    with torch.no_grad(), torch.autocast(**amp):
        pr = base(xs.to(dev))[-1].float().sigmoid()
    return [F.interpolate(_crop(p, SIZE, s)[0][None], size=s, mode="area")[0, 0].cpu().numpy() >= 0.5
            for p, s in zip(pr, shapes)]


def val_composites(model, thrs=(0.5,)):
    hit = {}
    # EoMT-L keeps its optimizer state on the card through an eval: 8 at a time
    for k in range(0, len(VAL), 8 if EOMT else 16):
        chunk = VAL[k:k + (8 if EOMT else 16)]
        xs = torch.stack([x for x, _ in chunk])
        shapes = [i.shape for _, i in chunk]
        for (p, ml), fg, (_, inst) in zip(predict(model, xs), student_fg(xs, shapes), chunk):
            isl = objects.pieces(fg, bridge=None)
            hit["islands"] = hit.get("islands", 0) + objects.match(isl, inst)
            for t in thrs:
                own = instances(p, ml, inst.shape, t)
                hit[f"m2f@{t}"] = hit.get(f"m2f@{t}", 0) + objects.match(own, inst)
                hit[f"split@{t}"] = hit.get(f"split@{t}", 0) + objects.match(split(isl, own), inst)
                hit[f"fill@{t}"] = hit.get(f"fill@{t}", 0) + objects.match(fill(fg, p, ml, t), inst)
    return {k: f"{v}/{len(VAL)}" for k, v in hit.items()}


def val_real(model):
    ious = []
    for k in HELD:
        path = real_paths[int(REAL[k])]
        (p, ml), = predict(model, objects_bank.model_x(path, SIZE)[None])
        t = T[k] >= 128
        q = instances(p, ml, t.shape, native=Image.open(path).size[::-1]) > 0
        ious.append((t & q).sum() / (t | q).sum() if (t | q).any() else 1.0)
    return float(np.median(ious)), float(np.mean(np.array(ious) >= 0.9))


def real_str(r):
    return f"union median IoU {r[0]:.3f}, >= 0.9 {r[1]:.0%}"


def smi():
    return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip() or "?"


# --- train -----------------------------------------------------------------------------

def cards_str(c):
    return (f"held cards m2f {c[0]}/{len(HELD_C)} (any right cut {c[12]}, {N_ALT} kept;"
            f" fair {c[4]}/{len(FAIR_C)}, joins {c[5]}/{N_JOIN}),"
            f" snap {c[6]} (fair {c[7]}), fill {c[1]}/{len(HELD_C)}, text as object {c[2]}/{c[3]},"
            f" pieces on multi-piece cards {c[8]}/{c[9]} (fair {c[10]}/{c[11]})")


def trees(model):
    return tree_str(val_tree(model)) + " | three levels " + tree_str(val_tree(model, TREE_VAL3))[6:]


def tree_str(t):
    return (f"tree: top level {t[0]}/{len(TREE_VAL)}, parent right {t[1]:.3f} (children {t[2]:.3f}),"
            f" nodes found {t[3]:.3f}; parent by containment {t[4]:.3f} (children {t[5]:.3f}, roots {t[6]:.3f})")


if CARDS:
    # said before a run is an hour in: --pairs with no part node would train the control again,
    # and a merged card that cannot be built would stop a loader thread at its first draw
    print(f"merged cards: {sum(int(card(i, p)[1].max()) for i, (p, _) in MERGED.items())} graded sprites on {len(MERGED)}", flush=True)
    print(f"{len(set(TRAIN_C))} training cards, {len(HELD_C)} held ({len(PAIR_HELD & {i for i, _ in HELD_C})} for the pairs,"
          f" {len(PAIR_VAL)} with a graded part); {len(MERGED)} merged cards labelled by their pairs, {len(JOINED)} join cards; {len(PAIR_C)} pair cards in the parent loss,"
          f" {sum(int((tree_masks([c[1], c[3]])[1] == 2).sum()) for c in (card(*r) for r in PAIR_C))} part nodes", flush=True)

# held cards with a hand fix: the joins' yardstick - joined pieces as one top-level object
N_JOIN = sum(objects._fixed(i).exists() for i, _ in HELD_C)

if STEPS:
    if EOMT:
        # EoMT's layer-wise decay: block i of L at LR x 0.8^(L-1-i), the patch
        # embedding below the first block, everything that reads queries at LR
        L = m2f.config.num_hidden_layers
        def lr_of(n):
            if n.startswith("layers."):
                return LR * LLRD ** (L - 1 - int(n.split(".")[1]))
            return LR * LLRD ** L if n.startswith("embeddings.") else LR
        groups = {}
        for n, p in m2f.named_parameters():
            if FREEZE and (n.startswith("embeddings.") or n.startswith("layers.") and int(n.split(".")[1]) < FREEZE):
                p.requires_grad_(False)
                continue
            groups.setdefault(lr_of(n), []).append(p)
        groups = [{"params": v, "lr": k} for k, v in sorted(groups.items())]
    else:
        bb = [p for n, p in m2f.named_parameters() if ".encoder." in n and "pixel_level_module" in n]
        ids = {id(p) for p in bb}
        # the backbone at a tenth of the rate, as Mask2Former's own recipe trains it
        groups = [{"params": bb, "lr": LR / 10}, {"params": [p for p in m2f.parameters() if id(p) not in ids], "lr": LR}]
    # at 960 the first step fits and every later one ran out in composites at a
    # 10.6 GB peak: AdamW's two fp32 moments arrive with step 1 (2.4 GB on
    # EoMT-L). bitsandbytes' 8-bit moments are a quarter of that
    if ADAM8:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, weight_decay=0.05)
    else:
        opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=STEPS, pct_start=0.03)
    rng = np.random.default_rng(0)
    t0, tot, utot, ctot, ptot, best, oom = time.time(), 0.0, 0.0, 0.0, 0.0, -1, 0
    print(f"{len(groups)} lr groups, {min(g['lr'] for g in groups):.2e} to {LR}", flush=True)

    def seg(x, ms, share):
        """Mask2Former's loss (+ the parent pointer's) on one chunk, backward
        at `share` of the step, so chunks of 2 add up to the batch's mean."""
        with torch.autocast(**amp):
            o = m2f(pixel_values=x, mask_labels=[m for m, _, _ in ms], class_labels=[c for _, c, _ in ms])
        pl = parent_loss(o, [p for _, _, p in ms]) if TREE else torch.zeros((), device=dev)
        (share * (o.loss + PARENT * pl)).backward()
        return o.loss.item() * share, pl.item() * share

    t_eval = time.time()
    for step, (x, ms, rx, rt, cx, cms) in enumerate(util.tmap(batch, range(STOP), workers=1 if SMOKE else 10), 1):
        m2f.train()
        # flips and right-angle turns only: pixel art augments inside the medium
        k, fl = int(rng.integers(4)), rng.random() < 0.5
        aug = lambda t: (t.flip(-1) if fl else t).rot90(k, (-2, -1))
        # masks go to the card a chunk at a time: a batch of big sheets is hundreds of
        # 640x640 masks, and held there through the card phase EoMT-L ran out on every step
        put = lambda ts: [(aug(m).to(dev), c.to(dev), p) for m, c, p in ts]
        opt.zero_grad()
        phase = "composites"
        try:
            # each group, and each chunk of one, its own backward, so no two graphs share the card
            for j in range(0, len(x), CHUNK):
                a, b = seg(aug(x[j:j + CHUNK]).to(dev), put(ms[j:j + CHUNK]), min(CHUNK, len(x) - j) / len(x))
                tot, ptot = tot + a, ptot + b
            phase = "union"
            if rx is not None:
                # chunked like the groups above: whole, it was the step that ran out at 960
                for j in range(0, len(rx), CHUNK):
                    with torch.autocast(**amp):
                        o = m2f(pixel_values=aug(rx[j:j + CHUNK]).to(dev))
                    ul = union_loss(o, aug(rt[j:j + CHUNK]).to(dev))      # in fp32: BCE refuses autocast
                    (UNION * ul * min(CHUNK, len(rx) - j) / len(rx)).backward()
                    utot += ul.item() * min(CHUNK, len(rx) - j) / len(rx)
            phase = "cards"
            if cx is not None:
                for j in range(0, len(cx), CHUNK):
                    a, b = seg(aug(cx[j:j + CHUNK]).to(dev), put(cms[j:j + CHUNK]), min(CHUNK, len(cx) - j) / len(cx))
                    ctot, ptot = ctot + a, ptot + b
        except torch.OutOfMemoryError:
            # a batch of crowded sheets: skipped and counted, not hours of run lost
            oom += 1
            print(f"  step {step}: out of memory in {phase} at {torch.cuda.max_memory_allocated() >> 20} MiB peak, {len(cms or [])} card samples of up to"
                  f" {max((len(c) for _, c, _ in cms or []), default=0)} pieces", flush=True)
            del x, ms
            opt.zero_grad()
            torch.cuda.empty_cache()
            continue
        torch.nn.utils.clip_grad_norm_(m2f.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or SMOKE:
            d = 1 if SMOKE else 100
            print(f"step {step}/{STEPS}: loss {tot / d:.3f}, union {utot / d:.3f}, cards {ctot / d:.3f}, "
                  f"parent {ptot / d:.3f}, {(time.time() - t0) / step:.2f}s/step, GPU {smi()}, "
                  f"{oom} batches skipped", flush=True)
            tot = utot = ctot = ptot = 0.0
        if time.time() - t_eval >= EVAL_S or step == STOP:
            m2f.eval()
            v, r = val_composites(m2f), val_real(m2f)
            c = val_cards(m2f) if CARDS else None
            print(f"  step {step}:", v, "| real:", real_str(r), "|", cards_str(c) if c else "",
                  "|", trees(m2f) if TREE else "", "|", val_pairs(m2f) if CARDS else "", flush=True)
            # one file overwritten rather than one per eval: 16 evals of L are 20 GB
            torch.save(m2f.state_dict(), OUT / "last.pt")
            # the fine-tune is for the real outline; the composites only must not fall
            # with cards, the held rights decide and the real outline breaks ties
            score = c[0] + r[0] if CARDS else r[0] if INIT else int(v["m2f@0.5"].split("/")[0])
            if score > best:
                best = score
                torch.save(m2f.state_dict(), OUT / "best.pt")
                print(f"  best so far: step {step}", flush=True)
            t_eval = time.time()
    m2f.load_state_dict(torch.load(OUT / "best.pt", map_location=dev))

m2f.eval()
DEAL_HELD = "--deal-held" in sys.argv     # with --load: deal the held rights this cut misses (objb)
DECODE = int(next((a[9:] for a in sys.argv if a.startswith("--decode=")), SIZE * 3 // 2))
WINDOW = "--window" in sys.argv     # with --deal-held or --deal: long images through window_cut
CELLS = int(next((a[8:] for a in sys.argv if a.startswith("--cells=")), 0))   # with --load: N whole val big sheets + the graded gutter sheets
HELD_ONLY = "--held" in sys.argv     # with --load: the tree, then the held cards under each decode, and exit
PROPOSE = "--propose" in sys.argv   # with --load: the join card's cut (`finest` + `tidy`) on the held cards, and 30 merged cards to look at
# with --load: deal N join cards (/label?q=objj) - the cut as proposal, the owner's taps as the label
DEAL_JOIN = int(next((a[12:] for a in sys.argv if a.startswith("--deal-join=")), 0))


def whole_cut(path, shape, size=SIZE, dec=None):
    """`dec` is the decode: `instances` (the top level), or `finest`."""
    (p, ml), = predict(m2f, objects_bank.model_x(path, size)[None], bool(dec))
    return (dec or instances)(p, ml, shape, size=size)


def window_cut(path, shape, size=SIZE, dec=None):
    """`whole_cut` on an image under objects.LONG; a longer one is cut in
    square windows along its long axis (`objects.windows`), each at the
    integer scale of the short side with its own queries, and stitched where
    they overlap (`objects.stitch`)."""
    ws = objects.windows(shape)
    if len(ws) == 1:
        return whole_cut(path, shape, size, dec)
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert("RGBA")
    if im.size != shape[::-1]:      # the stored cut is on the native grid; a capped file is not
        im = im.resize(shape[::-1], Image.NEAREST)
    cuts = []
    for c in range(0, len(ws), 16):
        chunk = ws[c:c + 16]
        xs = torch.stack([objects_bank.model_x(im.crop((x.start, y.start, x.stop, y.stop)), size) for y, x in chunk])
        cuts += [(y, x, (dec or instances)(p, ml, (y.stop - y.start, x.stop - x.start), size=size))
                 for (y, x), (p, ml) in zip(chunk, predict(m2f, xs, bool(dec)))]
    return objects.stitch(shape, cuts)


def letterbox_cut(path, shape):
    """The image padded to a square with its commonest border colour, so the
    model's square input does not stretch it: model_x squashes a 1200x600
    sheet's sprites to half their width."""
    from pad import caption
    im = caption.prepare(path)
    w, h = im.size
    a = np.asarray(im)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    cols, n = np.unique(edge, axis=0, return_counts=True)
    sq = Image.new("RGB", (max(w, h),) * 2, tuple(int(v) for v in cols[n.argmax()]))
    sq.paste(im, (0, 0))
    (p, ml), = predict(m2f, objects_bank.model_x(sq, SIZE)[None])
    g = ml.shape[-1]
    ml = ml[:, :max(1, round(g * h / max(w, h))), :max(1, round(g * w / max(w, h)))]
    return instances(p, ml, shape)


def held_by(cut_fn):
    """{card: (matches its own cut, matches any right cut)} on the held cards."""
    per = {}
    for i, path in HELD_C:
        own, *rest = held_refs(i)
        c = cut_fn(path, own.shape)
        ok = bool(objects.match(c, own))
        per[i] = (int(ok), int(ok or any(objects.match(c, r) for r in rest)))
    return per


SKIP = DEAL or MONTAGE or TILES or PSEUDO_N or HELD_ONLY or DEAL_HELD or CELLS or PROPOSE or DEAL_JOIN
if not (DECK or SKIP):
    print("final:", val_composites(m2f, (0.3, 0.5, 0.7)), "| real:", real_str(val_real(m2f)),
          "|", trees(m2f) if TREE else "", flush=True)
if HELD_C and not SKIP:
    print("final", cards_str(val_cards(m2f)), flush=True)

# --- a GIF montage frame by frame -------------------------------------------------------------

def cut(path, grid=None):
    """The model's own cut, one montage frame at a time. Whole, a 38-frame
    GIF is ~230 sprites against 100 queries, each frame squeezed to a few
    pixels of the input: 589577 came back 75 coloured and the rest dark."""
    a = bg.open_rgba(path)
    lab = np.zeros(a.shape[:2], np.int32)
    for ys, xs in objects.cells(a.shape[:2], grid):
        if not a[ys, xs].size:
            continue
        (p, ml), = predict(m2f, objects_bank.model_x(Image.fromarray(np.ascontiguousarray(a[ys, xs])), SIZE)[None])
        c = instances(p, ml, a[ys, xs].shape[:2])
        lab[ys, xs] = np.where(c > 0, c + lab.max(), 0)
    return lab


def tiles(path):
    """[(rows, cols, labels)] of the model's cut of overlapping square tiles,
    half a side apart, minus every piece touching a tile edge that is not
    the image's - its neighbour tile holds it whole. A sheet past 100 objects
    left most of them dark however it was squeezed: 7 of the m2f deck's 9
    MISSED are not montages (3397844's beads, 4396615's crewmates). On the
    m2f deck it adds pieces to 8 of them and to 16 of 351 rights, 2 of those
    by the dozen (backdrop tufts, text), so it is not the default decode;
    its near-complete cuts of four MISSED sheets are training labels."""
    from scipy import ndimage
    a = bg.open_rgba(path)
    H, W = a.shape[:2]
    s = max(64, min(H, W, -(-max(H, W) // 2)))
    starts = lambda n: sorted({*range(0, max(1, n - s + 1), s // 2), max(0, n - s)})
    out = []
    for y in starts(H):
        for x in starts(W):
            ys, xs = slice(y, y + s), slice(x, x + s)
            (p, ml), = predict(m2f, objects_bank.model_x(Image.fromarray(np.ascontiguousarray(a[ys, xs])), SIZE)[None])
            c = instances(p, ml, a[ys, xs].shape[:2])
            h, w = c.shape
            inner = np.zeros_like(c, bool)
            inner[0, :], inner[-1, :], inner[:, 0], inner[:, -1] = y > 0, y + h < H, x > 0, x + w < W
            c[np.isin(c, np.unique(c[inner & (c > 0)]))] = 0
            out.append((ys, xs, c))
    return out


def by_cell(lab, grid):
    """`lab` with no piece across a montage cell, as `objects.islands` cuts:
    the whole sheet's cut joined touching frames (559786's heads, 5496472's
    sheep, 4 of the m2f deck's 18 MERGED)."""
    out = np.zeros_like(lab)
    for ys, xs in objects.cells(lab.shape, grid):
        c = lab[ys, xs]
        inv = np.unique(c, return_inverse=True)[1].reshape(c.shape) + (c.min() > 0)     # 1.. for pieces
        out[ys, xs] = np.where(c > 0, inv + out.max(), 0)
    return objects._renumber(out)


def missed(whole, parts, cover=0.2, least=0.5):
    """`whole` plus each piece of `parts` (rows, cols, labels - a montage's
    frames, or `tiles`) it left dark (under `cover` of it coloured, counting
    what an earlier tile added, so an overlap is added once) and at least
    `least` of its median piece. Per frame alone fixes 589577 but parts a
    panel graded right as one piece into its icons (493620: 16 -> 216); a
    piece the whole sheet already coloured is never re-cut here. Without
    `least`, 367976 (graded right) gained ~48 specks."""
    out = whole.copy()
    sizes = np.bincount(whole.ravel())[1:]
    floor = least * np.median(sizes[sizes > 0]) if (sizes > 0).any() else 0
    for ys, xs, lab in parts:
        o = out[ys, xs]                 # a view: writes land in `out`
        for k in range(1, lab.max() + 1):
            m = lab == k
            if m.sum() >= max(floor, 1) and (o[m] > 0).mean() < cover:
                o[m & (o == 0)] = out.max() + 1
    return out


if DEAL_HELD:
    # the held rights this model's cut does not reproduce, dealt to
    # /label?q=objb: a right that the cut misses may be a second acceptable
    # cut rather than a wrong one, and `match` cannot tell them apart. A cut
    # that reproduces any right cut (`held_refs`) is right by the owner's own
    # answer and is not asked, so dealing every challenger's rest is what
    # makes "any right cut" a fair comparison. Each deal rewrites `objects.B`,
    # which is why the rights are kept (N_ALT, above) before it runs. Decoded
    # at DECODE, the best of the --held decodes (960: 168/241)
    from pad import pg
    from pad.db import utcnow
    dealt, agree = [], 0
    for k, (i, path) in enumerate(HELD_C):
        cut = (window_cut if WINDOW else whole_cut)(path, held_refs(i)[0].shape, DECODE)
        if any(objects.match(cut, r) for r in held_refs(i)):
            agree += 1
            continue
        dealt.append((i, objects._save(i, cut, "student", cut > 0, objects.B)
                      | {"deck": "held", "cut": f"{LOAD}@{DECODE}{' window' if WINDOW else ''}"}))
    now, order = utcnow(), np.random.default_rng(0).permutation(len(dealt))
    db.executemany(pg.FACT, [(i, objects.CARD_B, "probe:pieces", json.dumps(v), float(o), now)
                             for o, (i, v) in zip(order, dealt)])
    db.commit()
    print(f"{agree}/{len(HELD_C)} held cards reproduced; {len(dealt)} dealt to /label?q=objb", flush=True)
    sys.exit()

def ink_boxes(a, grid):
    """Each gutter cell's ink bbox (`groups.detect_sheet`'s grid, the
    backdrop by `groups._bg_mask`) and the ink mask."""
    from pad import groups
    ink = ~groups._bg_mask(a)
    boxes = []
    for y0, y1 in grid[0]:
        for x0, x1 in grid[1]:
            r, c = np.nonzero(ink[y0:y1, x0:x1])
            if len(r) >= objects.SPECK:
                boxes.append((y0 + r.min(), y0 + r.max() + 1, x0 + c.min(), x0 + c.max() + 1))
    return boxes, ink


def cell_cut(a, boxes, ink, size):
    """The model's cut of each sheet cell cropped to its ink: a cell holds
    one drawing on a known backdrop, so the crop is the sprite filling the
    input at a small size, not 1/60th of a 640 squash of the whole sheet.
    `size` 0 is no model: each cell's ink is one object."""
    lab = np.zeros(a.shape[:2], np.int32)
    if not size:
        for k, (y0, y1, x0, x1) in enumerate(boxes, 1):
            lab[y0:y1, x0:x1][ink[y0:y1, x0:x1]] = k
        return objects._renumber(lab)
    for k in range(0, len(boxes), 32):
        chunk = boxes[k:k + 32]
        xs = torch.stack([objects_bank.model_x(Image.fromarray(np.ascontiguousarray(a[y0:y1, x0:x1])), size)
                          for y0, y1, x0, x1 in chunk])
        for (y0, y1, x0, x1), (p, ml) in zip(chunk, predict(m2f, xs)):
            c = instances(p, ml, (y1 - y0, x1 - x0), size=size)
            lab[y0:y1, x0:x1] = np.where(c > 0, c + lab.max(), lab[y0:y1, x0:x1])
    return objects._renumber(lab)


if CELLS:
    from pad import groups
    rng = np.random.default_rng(0)
    sheets = []     # (name, RGBA on the label's grid, labels): the val bank's sprites, never trained on
    while len(sheets) < CELLS:
        got = objects_bank.big_sheet(rng, objects_bank.SPR[1], None, crop=False)
        if got is not None:
            sheets.append((f"val{len(sheets)}", np.asarray(got[0].convert("RGBA")), got[1]))
    n_val = len(sheets)
    for i, path in RIGHT:     # train cards too: 41 of 1,848 rights are gutter sheets, 4 of them held
        ref = held_refs(i)[0]
        im = Image.open(path).convert("RGBA")
        a = np.asarray(im if im.size == ref.shape[::-1] else im.resize(ref.shape[::-1], Image.NEAREST))
        if groups.detect_sheet(a):
            sheets.append((i, a, ref))
    from scipy import ndimage
    # a val sheet's grid is known, and its every cell one single-object sprite, so
    # the cell's ink bbox is the label's: detect_sheet found 3 of 12 of them and
    # passed none, since 3-12 drawings fail its equal-ink test and gap 0 leaves no gutter
    boxes = [([(y.start, y.stop, x.start, x.stop) for y, x in ndimage.find_objects(ref)], ref > 0)
             for _, _, ref in sheets[:n_val]] + [ink_boxes(a, groups.detect_sheet(a)) for _, a, _ in sheets[n_val:]]
    print(f"{n_val} val sheets ({sum(len(b) for b, _ in boxes[:n_val])} cells), {len(sheets) - n_val} graded gutter sheets"
          f" ({sum(len(b) for b, _ in boxes[n_val:])} cells)", flush=True)
    res = {}
    # no model is right by construction on the val sheets; on the graded ones it is the yardstick
    for name, fn in (("window", None), *((f"cells {s}", s) for s in (640, 320, 192)), ("cells, no model", 0)):
        t, r = time.time(), {}
        for (k, a, ref), (bx, ink) in zip(sheets, boxes):
            c = window_cut(Image.fromarray(a), ref.shape) if fn is None else cell_cut(a, bx, ink, fn)
            h, tot = objects.found(c, ref)
            r[k] = (int(objects.match(c, ref)), int(h), int(tot))
        res[name] = r
        val, real = [v for k, v in r.items() if str(k).startswith("val")], [v for k, v in r.items() if not str(k).startswith("val")]
        print(f"{name}: val sheets all right {sum(v[0] for v in val)}/{len(val)}, pieces {sum(v[1] for v in val)}/{sum(v[2] for v in val)}"
              f" | graded sheets all right {sum(v[0] for v in real)}/{len(real)}, pieces {sum(v[1] for v in real)}/{sum(v[2] for v in real)}"
              f" | {time.time() - t:.0f}s, {smi()}", flush=True)
    (OUT / "cells.json").write_text(json.dumps({k: {str(i): v for i, v in r.items()} for k, r in res.items()}))
    sys.exit()

def joined(prop, gold):
    """(`prop` with each piece given to the `gold` object most of it lies on,
    taps that took, pieces lying mostly on nothing): the card after the best
    joins a person could make. A card this does not make right is one no
    join repairs - a piece over two objects, or an object left dark."""
    n, g = int(prop.max()) + 1, int(gold.max()) + 1
    hit = np.bincount((prop.astype(np.int64) * g + gold).ravel(), minlength=n * g).reshape(n, g)
    to = hit.argmax(1)
    to[0] = 0
    k = np.bincount(to[1:], minlength=g)[1:]
    return to[prop], int((k - 1).clip(min=0).sum()), int((to[1:] == 0).sum())


if PROPOSE:
    lossy_of = dict(db.execute("SELECT id, was_lossy FROM images WHERE id = ANY(?)", ([i for i, _ in HELD_C],)).fetchall())
    decs = (("top level", None, False), ("top level, tidied", None, True),
            *((f"finest, parts at {t}, tidied", functools.partial(finest, part=t), True) for t in (0.5, 0.7, 0.9)))
    res = {}
    for name, dec, td in decs:
        t, r = time.time(), {}
        for i, path in HELD_C:
            gold = held_refs(i)[0]
            c = window_cut(path, gold.shape, DECODE, dec)
            if td:
                c = tidy(c, path, bool(lossy_of.get(i)))
            # the gold holds no text and the proposal's text pieces are pieces: off, as the gold has them
            c = np.where(text_of(i, levels(i, objects.refs(i)[0])[0])[1] > 0, 0, c)
            j, taps, loose = joined(c, gold)
            r[i] = (int(objects.match(c, gold)), int(objects.match(j, gold)), objects.parted(gold, c), objects.parted(c, gold),
                    int(c.max()), int(gold.max()), taps, loose)
        res[name] = r
        v = np.array(list(r.values()))
        print(f"{name}: right as cut {v[:, 0].sum()}/{len(v)}, right after the best joins {v[:, 1].sum()}"
              f" | cards with a piece over two objects {(v[:, 2] > 0).sum()} ({v[:, 2].sum()} pieces),"
              f" objects cut apart {v[:, 3].sum()} | pieces a card p50 {np.median(v[:, 4]):.0f} p90 {np.percentile(v[:, 4], 90):.0f}"
              f" (gold {np.median(v[:, 5]):.0f}, {np.percentile(v[:, 5], 90):.0f}), taps p50 {np.median(v[:, 6]):.0f}"
              f" p90 {np.percentile(v[:, 6], 90):.0f} mean {v[:, 6].mean():.1f}, pieces on nothing {v[:, 7].sum()}"
              f" | {time.time() - t:.0f}s", flush=True)
    (OUT / "propose.json").write_text(json.dumps({k: {str(i): v for i, v in r.items()} for k, r in res.items()}))
    # the cards the owner graded merged4 pairs on, then other merged cards: the cuts the pair decks failed on
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, i.was_lossy, (SELECT count(*) FROM answers a WHERE a.image_id = c.image_id"
        " AND a.task LIKE 'f:objp:merged4-%') n FROM image_facts c JOIN images i ON i.id = c.image_id"
        f" WHERE c.attr = 'obj:card' AND i.state = 'live' AND {pg.gate_sql()} AND (SELECT a.value FROM answers a"
        " WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1) = 'merged'"
        " ORDER BY n DESC, hashint4(c.image_id::int) LIMIT 30").fetchall()
    (OUT / "propose").mkdir(exist_ok=True)
    for i, path, lossy, n in rows:
        shape = bg.open_rgba(path).shape[:2]
        for name, dec in (("top", None), ("fine", finest), ("fine9", functools.partial(finest, part=0.9))):
            c = tidy(window_cut(path, shape, DECODE, dec), path, bool(lossy))
            Image.fromarray(np.minimum(c, 65535).astype(np.uint16)).save(OUT / "propose" / f"{i}_{name}.png")
        print(f"  {i}: {n} merged4 answers, {c.max()} pieces", flush=True)
    sys.exit()

if DEAL_JOIN:
    # the object cards graded merged or split and not yet a join card, a
    # merged one first: the cuts the whole-card grade could only call wrong,
    # which are not held cards (those are rights). Top level tidied, with
    # text, and the 0.9 parts under it for `open` (`objects.J`'s comment
    # has the held-card numbers that chose them)
    from pad.db import utcnow
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, i.was_lossy FROM image_facts c JOIN images i ON i.id = c.image_id,"
        " LATERAL (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj'"
        "   ORDER BY a.at DESC LIMIT 1) v"
        f" WHERE c.attr = 'obj:card' AND i.state = 'live' AND {pg.gate_sql()} AND v.value IN ('merged', 'split')"
        " AND NOT EXISTS (SELECT 1 FROM image_facts j WHERE j.image_id = c.image_id AND j.attr = ?)"
        " ORDER BY v.value, hashint4(c.image_id::int) LIMIT ?", (objects.CARD_J, DEAL_JOIN)).fetchall()
    dealt = []
    for k, (i, path, lossy) in enumerate(rows):
        shape = bg.open_rgba(path).shape[:2]
        top, fine = (tidy(window_cut(path, shape, DECODE, functools.partial(finest, part=p)), path, bool(lossy))
                     for p in (2.0, 0.9))       # no part scores 2: the top level alone, text with it
        if top.max():
            dealt.append((i, [v | {"cut": f"{LOAD}@{DECODE} window"} for v in objects.save_join(i, top, fine)]))
        if k % 25 == 24:
            print(f"  {k + 1}/{len(rows)}", flush=True)
    print(f"{len(objects.deal_join(db, dealt))} join cards on {len(dealt)} images dealt to /label?q=objj", flush=True)
    sys.exit()

if HELD_ONLY:
    if TREE:
        print(trees(m2f), flush=True)
    big = SIZE * 2
    # route: the whole cut first; a sheet it parts into 4+ pieces is cut again at 2x
    routed = lambda path, shape: (lambda c: whole_cut(path, shape, big) if c.max() >= 4 else c)(whole_cut(path, shape))
    tiled = lambda path, shape: missed(whole_cut(path, shape), tiles(path))
    # fix 1's yardstick: the 45 held cards past objects.LONG, 35 acceptable at the graded 960 squash
    long_c = [i for i, _ in HELD_C if len(objects.windows(held_refs(i)[0].shape)) > 1]
    res = {}
    # --pix already pads to the square, and letterbox_cut's own crop of the
    # logits then left _crop a zero-height window to cut again
    for name, fn in (("whole", whole_cut), *((("letterbox", letterbox_cut),) if not PIX else ()),
                     (f"{SIZE * 3 // 2}", lambda path, shape: whole_cut(path, shape, SIZE * 3 // 2)),
                     (f"{big}", lambda path, shape: whole_cut(path, shape, big)),
                     (f"route {big} at 4+", routed), ("whole+tiles", tiled),
                     ("window", window_cut), (f"window {SIZE * 3 // 2}", lambda path, shape: window_cut(path, shape, SIZE * 3 // 2))):
        t = time.time()
        res[name] = held_by(fn)
        print(f"held cards, {name}: {sum(v for v, _ in res[name].values())}/{len(HELD_C)}"
              f" (any right cut {sum(a for _, a in res[name].values())};"
              f" fair {sum(v for i, (v, _) in res[name].items() if i in FAIR_C)}/{len(FAIR_C)};"
              f" long {sum(res[name][i][1] for i in long_c)}/{len(long_c)} any), {time.time() - t:.0f}s", flush=True)
    (OUT / "held_decodes.json").write_text(json.dumps({"per": {k: {i: list(v) for i, v in r.items()} for k, r in res.items()},
                                                       "fair": sorted(FAIR_C), "long": long_c}))
    sys.exit()


if MONTAGE:
    # every student card that is a montage: against a graded-right islands cut
    # (exact labels) it is a match; on the m2f deck, whose stored cut is the
    # whole-sheet one, pieces whole vs per frame and a render for the eye
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, s.meta->'grid', pad_json(c.value)->>'deck', jsonb_exists(pad_json(c.value), 'cut'),"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1)"
        " FROM image_facts c JOIN images i ON i.id = c.image_id JOIN image_side s ON s.image_id = i.id"
        " WHERE c.attr = 'obj:card' AND pad_json(c.value)->>'source' = 'student'"
        " AND jsonb_exists(s.meta->'grid', 'cells') ORDER BY 1" + (" LIMIT 3" if SMOKE else "")).fetchall()
    (OUT / "montage").mkdir(exist_ok=True)
    hit = {"whole": 0, "frames": 0, "missed": 0}
    n_right = 0
    for i, path, grid, deck, m2f_cut, ans in rows:
        stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
        whole = cut(path)
        frames = cut(path, grid)
        both = missed(whole, [(slice(None), slice(None), frames)])
        if ans == "right" and not m2f_cut:
            # match's default `minor` (2% of the subject) is above every piece
            # of a 200-sprite sheet; half the mean piece keeps them graded
            n_right += 1
            minor = 0.5 / max(1, stored.max())
            hit["whole"] += bool(objects.match(whole, stored, minor=minor))
            hit["frames"] += bool(objects.match(frames, stored, minor=minor))
            hit["missed"] += bool(objects.match(both, stored, minor=minor))
        Image.fromarray(frames.astype(np.uint16)).save(OUT / "montage" / f"{i}_frames.png")
        Image.fromarray(both.astype(np.uint16)).save(OUT / "montage" / f"{i}_missed.png")
        print(f"  {i} {deck or 'yard'} {ans}: stored {stored.max()}, whole {whole.max()}, frames {frames.max()},"
              f" whole+missed {both.max()}"
              f" pieces, {len(objects.cells(stored.shape, grid))} frames", flush=True)
    print(f"montage cards {len(rows)}; on {n_right} graded-right islands cuts the cut matches:"
          f" whole {hit['whole']}, per frame {hit['frames']}, whole+missed {hit['missed']}", flush=True)
    sys.exit()

if TILES:
    # the m2f deck's stored cut is this model's whole one (a montage's plus its
    # frames): what tiles add to a right is a break, to a MISSED a fix
    # every model-cut deck; only cuts of at least DENSE pieces are tiled. On
    # the 800 graded m2f/m2f2/hard cards that gate holds 51 of the 60 missed
    # and merged sheets and 22 of ~700 rights
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, s.meta->'grid', pad_json(c.value)->>'deck',"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1)"
        " FROM image_facts c JOIN images i ON i.id = c.image_id LEFT JOIN image_side s ON s.image_id = i.id"
        " WHERE c.attr = 'obj:card' AND (pad_json(c.value)->>'deck' LIKE 'm2f%' OR pad_json(c.value)->>'deck' = 'hard')"
        " ORDER BY 1" + (" LIMIT 3" if SMOKE else "")).fetchall()
    (OUT / "tiles").mkdir(exist_ok=True)
    moved = {}
    for i, path, grid, deck, ans in rows:
        if grid and "cells" in grid:
            continue
        stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
        if stored.max() < DENSE:
            continue
        t = tiles(path)
        both, alone = missed(stored, t), missed(np.zeros_like(stored), t, least=0)
        moved.setdefault(ans, []).append((i, int(stored.max()), int(both.max()), int(alone.max()),
                                          bool(objects.match(alone, stored))))
        Image.fromarray(np.minimum(both, 65535).astype(np.uint16)).save(OUT / "tiles" / f"{i}_both.png")
        Image.fromarray(np.minimum(alone, 65535).astype(np.uint16)).save(OUT / "tiles" / f"{i}_alone.png")
    for ans, v in sorted(moved.items()):
        print(f"{len(v)} {ans} (stored -> whole+tiles, tiles alone, alone matches stored):",
              ", ".join(f"{i} {a}->{b},{c}{'=' if m else ''}" for i, a, b, c, m in v), flush=True)
    sys.exit()

# --- a deck of the model's own cuts -------------------------------------------------------

if DEAL or PSEUDO_N:
    # fresh uniform student images, cut by the model: graded, the right share
    # is m2f's rate measured rather than read by eye off the moved deck cards,
    # and its rights are training labels, including the ones islands got wrong
    # a montage adds what each frame cut alone finds and the sheet left dark
    # (`missed`: 589577's ~60 dark birds, no graded right moved - --montage)
    def m2f_cut(i, path, grid):
        # --window: the decode the graded objb deck passed 218/241 held cuts of
        # (DECODE), long images in windows - the misses it left were long
        whole = window_cut(path, bg.open_rgba(path).shape[:2], DECODE) if WINDOW else cut(path)
        if grid and "cells" in grid:
            return by_cell(missed(whole, [(slice(None), slice(None), cut(path, grid))]), grid)
        # `tiles` alone past DENSE pieces: ungated it made objects of a right
        # card's grass tufts and text (426854 36 -> 71, 9055624 12 -> 45), but
        # at 40 it re-cuts 47 of the 60 dense MISSED and MERGED sheets of the
        # m2f, m2f2 and hard decks sprite by sprite, for 12 of ~1000 rights,
        # mostly text parted into words (--tiles)
        if whole.max() >= DENSE:
            return missed(np.zeros_like(whole), tiles(path), least=0)
        return whole
    def unsure(path):
        """How many of three flipped or turned reads cut the image unlike the
        plain one (0-3), plus one for a long image and one for a multi-piece
        cut: a uniform deck is 88% right, so most graded cards teach nothing
        new, a cut the model changes its mind about under a flip is where its
        wrongs are, and the owner's objb grades put 9 of 11 real misses on
        long cards and 9 of 11 on multi-piece ones."""
        shape = bg.open_rgba(path).shape[:2]
        x = objects_bank.model_x(path, SIZE)[None]
        back = [lambda t: t, lambda t: t.flip(-1), lambda t: t.rot90(-1, (-2, -1)), lambda t: t.rot90(1, (-2, -1))]
        got = predict(m2f, torch.cat([x, x.flip(-1), x.rot90(1, (-2, -1)), x.rot90(-1, (-2, -1))]))
        labs = [instances(p, f(ml), shape) for (p, ml), f in zip(got, back)]
        return sum(not objects.match(l, labs[0]) for l in labs[1:]) \
            + (len(objects.windows(shape)) > 1) + (labs[0].max() >= 2)
    if PSEUDO_N:
        # the deal's sampling under seeds no deck used (decks are 1 and 2), so
        # a pseudo label is never a card some later deal grades. Montages and
        # dense sheets are left out: their cut is a patchwork of decodes
        PSEUDO_DIR.mkdir(exist_ok=True)
        rows, kept, seed = [], [], 101
        while len(rows) < PSEUDO_N and seed < 110:
            rows += db.execute(
                "SELECT i.id, i.clean_path FROM image_facts f JOIN images i ON i.id = f.image_id"
                " LEFT JOIN image_side s ON s.image_id = i.id"
                " WHERE f.attr = ? AND f.source = 'student' AND i.state = 'live' AND i.clean_path IS NOT NULL"
                f" AND {pg.gate_sql()} AND NOT coalesce(jsonb_exists(s.meta->'grid', 'cells'), false)"
                " AND hashint4(i.id::int # ?) % 1000 = 0 AND NOT EXISTS (SELECT 1 FROM image_facts c"
                "   WHERE c.image_id = i.id AND c.attr = ?) AND EXISTS (SELECT 1 FROM image_facts m"
                "   WHERE m.image_id = i.id AND m.attr = 'medium:pixel' AND m.conf >= 0.5)",
                (bg.SUBJECT, seed, objects.CARD)).fetchall()
            seed += 1
        for k, (i, path) in enumerate(rows[:PSEUDO_N]):
            try:
                if unsure(path):
                    continue
                lab = cut(path)
            except Exception:
                continue
            if 0 < lab.max() < DENSE:
                Image.fromarray(lab.astype(np.uint16)).save(PSEUDO_DIR / f"{i}.png")
                kept.append((i, path))
            if k % 200 == 199:
                print(f"  pseudo: {k + 1}/{PSEUDO_N} cut, {len(kept)} kept", flush=True)
        (PSEUDO_DIR / "rows.json").write_text(json.dumps(kept))
        print(f"pseudo labels: {len(kept)} of {min(PSEUDO_N, len(rows))} agree under three flips and turns", flush=True)
        sys.exit()
    # --hard: a deck of unsure cuts, tagged apart so the uniform rate stays clean
    print(objects.deal(db, DEAL, seed=SEED, sources=("student",), deck=DECK_TAG, cutter=m2f_cut,
                       rank=unsure if HARD else None, width=WIDTH),
          "cards dealt to /label?q=obj", flush=True)
    sys.exit()

# --- the owner's deck ---------------------------------------------------------------------

# the held-out deck, then the training deck's wrongs: no right of theirs was
# trained on, so a decode that moves one is a candidate fix to look at
for deck in ("IS NULL", "= 'train'"):
    rows = db.execute(
        "SELECT * FROM (SELECT c.image_id, i.clean_path, i.was_lossy, s.meta->'grid',"
        " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1) ans"
        " FROM image_facts c JOIN images i ON i.id = c.image_id LEFT JOIN image_side s ON s.image_id = i.id"
        f" WHERE c.attr = 'obj:card' AND pad_json(c.value)->>'source' = 'student' AND pad_json(c.value)->>'deck' {deck}) d"
        + (" WHERE ans <> 'right'" if "train" in deck else "") + " ORDER BY 1" + (" LIMIT 5" if SMOKE else "")).fetchall()
    (OUT / "obj").mkdir(exist_ok=True)
    moved = {"m2f": [], "split": [], "fill": [], "zoom": []}
    for i, path, lossy, grid, ans in rows:
        a = bg.open_rgba(path)
        x = objects_bank.model_x(path, SIZE)[None]
        (p, ml), = predict(m2f, x)
        fg, = student_fg(x, [a.shape[:2]])
        stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
        own = instances(p, ml, a.shape[:2])
        for name, lab in (("m2f", own), ("split", split(stored, own, SHARE)), ("fill", fill(fg, p, ml)),
                          ("zoom", zoom(m2f, path, stored))):
            if not objects.match(lab, stored):
                moved[name].append((i, ans))
                Image.fromarray(lab.astype(np.uint16)).save(OUT / "obj" / f"{i}_{name}.png")
    for name, v in moved.items():
        print(f"obj {'training-deck wrongs' if 'train' in deck else 'deck student cards'}, {name}: {len(v)}/{len(rows)} move -",
              ", ".join(f"{i} {a}" for i, a in v), flush=True)
if DECK:
    sys.exit()

# --- rate ----------------------------------------------------------------------------------

mon = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                       stdout=subprocess.PIPE, text=True)
xs = torch.stack([x for x, _ in VAL[:16]])
t1 = time.time()
for _ in range(1 if SMOKE else 20):
    predict(m2f, xs)
    torch.cuda.synchronize() if amp["enabled"] else None
rate = (1 if SMOKE else 20) * len(xs) / (time.time() - t1)
mon.terminate()
u = [float(l) for l in mon.stdout.read().split() if l.strip()]
print(f"{rate:.0f} img/s on the model at batch {len(xs)}, GPU {np.mean(u[2:] or u or [0]):.0f}%", flush=True)

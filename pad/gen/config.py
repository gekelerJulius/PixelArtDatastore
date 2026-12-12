"""A recipe is a TOML file read into frozen dataclasses with no defaults, so a key that is missing, misspelt or
left over from a retired experiment stops the run before it touches the card. This replaced ~90 env knobs:
duo6 silently lost duo5's recipe because its settings came through an env inherited from another launcher.

What a run *is* lives in the recipe and is saved in every checkpoint; where it reads and writes (--out, --lora,
--hours, --prompts) are CLI arguments, so a resume can compare recipes without tripping over a path."""
import dataclasses
import tomllib
import typing


@dataclasses.dataclass(frozen=True)
class Sampler:
    """How a drawing is integrated and finished. Shared by the draw recipe and the trainer's rollout."""
    steps: int            # solver steps from noise to image
    shift: float          # SD3 timestep shift; the LoRA trained under 4
    cfg: float            # text guidance (caption against null)
    style_cfg: float      # style guidance (caption against its style-less form)
    cfg_t: tuple          # [lo, hi] of t where guidance is on; the solver's interval is strict at both ends
    t_fit: float          # t below which the palette is fitted and the prediction projected onto it
    t_freeze: float       # t below which the palette stops moving
    refine: str           # "" keeps the picked palette, "lloyd" Lloyd-moves it each step until t_freeze
    n_colors: int         # palette size when the prompt states none
    ncol_scale: float     # share of the caption's colour count to fit
    rich: int             # palette size for a "rich palette" prompt
    potts: tuple          # (soft, any) smoothness of the finishing relabel
    chroma: float         # chroma scale applied after the relabel
    lstretch: float       # Oklab L range scale about the mean, with the chroma scale
    twin: int             # colours closer than this CIELAB dE merge at the finish; 0 is off
    dither_hold: str      # "" relabels every pixel; "tagged" / "all" keep its 2x2 checkers on dither prompts / all


@dataclasses.dataclass(frozen=True)
class Draw:
    k: int                # display pixels per art pixel, a side
    quant: str            # "int8" | "nf4" | "" weight quantisation of the DiT
    seeds: int            # draws per prompt
    seed_batch: int       # draws per forward
    palette: str          # "fit" k-means the prediction, "head" asks the trained palette head
    dg: str               # discriminator-guidance heads (pad.gen.dg, probes/dg_gate.py); "" is off
    dg_w: float           # its weight; 1 is DG's theorem
    sampler: Sampler


@dataclasses.dataclass(frozen=True)
class Train:
    k: int
    quant: str
    # data and captions
    min_side: int         # art pixels, the shorter side of a training image
    max_side: int
    pref: float           # taste-model weight on sampling
    tokens: int           # display-pixel budget a side, before / k
    captions: str         # "plan" (plan captions at plan_share) | "parts" (object-part captions)
    plan_share: float
    hold: str             # held-out ids json, never trained on
    warm: str             # LoRA checkpoint a fresh run starts from
    # schedule and LoRA
    chunk: int            # rows per data chunk; captions are re-drawn per chunk
    ema: float
    t_mu: float           # logit-normal mean of the training t
    rot: bool             # right-angle rotations as augmentation
    max_skip: int         # steps a row may be skipped for size before the run stops
    rank: int
    # generator loss weights; critic terms are scaled by the adaptive weight, the rest are raw
    w_sig: float
    w_pix: float
    w_col: float
    w_full: float
    w_orph: float
    w_near: float
    w_txt: float
    w_mat: float
    # critics
    pix_net: str          # timm name of the pixel critic's backbone
    adt_k: int            # rollout draws per step
    adt_dwarm: int        # critic steps before the generator is pulled
    ncol_cap: int
    pull_crops: bool
    duo_acc: tuple        # (lo, hi) critic accuracy band that gates its pull
    duo_b: int
    duo_dsteps: int
    r1_pix: float
    r2_pix: float         # R2 on the full critic's fakes, where the generator stands (0 = off); R1 alone smooths only at reals
    sig_cr: float         # weight of the sig critic's consistency penalty under input noise (0 = off)
    sig_cr_sigma: float   # the perturbation's size: noise SD in [-1, 1] pixels; the share of pixels flipped for "flip"
    sig_cr_kind: str      # "noise" (off-palette), "adv" (along the critic's gradient) or "flip" (to a neighbour's colour)
    aug_flip: float       # share of pixels each critic input takes a 4-neighbour's colour (reals and fakes alike; 0 = off)
    full_adv: float       # share of pixels the full critic's own gradient recolours in an extra fake it trains on (0 = off)
    aug_shift: float      # SD of one per-image, per-channel offset on every colour at once, in [-1, 1] units (0 = off)
    pix_lr: float
    lr: float
    # online preference tuning in place of the pull (dpo.py): draws per G step (0 = off, the pull), DPO's beta, and the
    # reference LoRA the margin is measured against
    dpo: int
    dpo_beta: float
    dpo_ref: str
    distill: bool         # guidance distillation in place of the pull (distill.py): the teacher is warm's EMA at sampler.cfg
    flow_only: bool       # the flow loss alone: no fake drawn, the critics neither pull nor train
    accum: int            # rows per LoRA step, distill or flow_only (the pull's terms step per row)
    # palette head
    pal_aux: float
    pal_adv: float
    sampler: Sampler


@dataclasses.dataclass(frozen=True)
class Eam:
    """Efficient adjoint matching (eam_train.py, todo/186). The policy is the guided LoRA, sampled as deploy samples."""
    k: int
    quant: str
    warm: str             # the teacher: the frozen base velocity (guided at sampler.cfg / style_cfg) and the start
    head: str             # the reward head (reward.fit's head_<fakes>.pt)
    prompts: str          # [caption, h, w] json the x1 are drawn for; the reward head's text vectors share its order
    text: str             # those prompts' SigLIP text vectors (reward.feats text)
    lam: float            # reward weight; 1 tilts to the data if the head's logit is a calibrated density ratio
    c: float              # EAM's C; 1 is their shipped setting (eps term off)
    self_v: bool          # eam.target's self_v: the policy's own velocity for (eps - x1)
    n_t: int              # t values per x1, half from the clean 40% of the training grid, half from the noisy 60%
    seeds: int            # x1 per prompt, drawn in one batch
    samples: int          # x1 per optimizer step
    chunk: int            # prompts encoded at a time
    lr: float
    wd: float
    clip: float
    sampler: Sampler      # the x1 sampler: deploy's, at fewer steps


@dataclasses.dataclass(frozen=True)
class EamStudent(Eam):
    """EAM on the pixel student (probes/student_eam.py), its own table so Iris's recipe and checkpoints keep their keys.
    warm is a student_swap CKPT[:W] spec; k is 1 (it draws native pixels); quant is unused; of the sampler only
    steps and cfg are read, since the student's x1 are drawn as student_swap draws them (its schedule and finish)."""
    rank: int             # the student's LoRA rank: Iris's comes from its warm adapter, the student's starts at zero; 0 trains every weight
    warmup: int           # optimizer steps of linear LR ramp: fresh Adam's first step moves every weight by lr, which on all
                          # 97M weights at 1e-4 took loss_clean 0.17 -> 14.7 in one step (2026-11-08)


def _build(cls, d, where):
    """Dict -> CLS, refusing unknown and missing keys and nesting dataclasses by their annotation."""
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    if extra := set(d) - names:
        raise ValueError(f"{where}: unknown key(s) {sorted(extra)}")
    if missing := names - set(d):
        raise ValueError(f"{where}: missing key(s) {sorted(missing)}")
    out = {}
    for n in names:
        t, v = hints[n], d[n]
        if dataclasses.is_dataclass(t):
            v = _build(t, v, f"{where}.{n}")
        elif t is tuple:
            v = tuple(v)
        elif t is float and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        if not isinstance(v, t):
            raise ValueError(f"{where}.{n}: {v!r} is not {t.__name__}")
        out[n] = v
    return cls(**out)


def _set(d, sets):
    """Apply 'a.b=value' overrides, VALUE parsed as TOML, so --set train.ema=0.99 and --set train.captions=\"parts\"."""
    for s in sets:
        key, _, val = s.partition("=")
        *path, last = key.split(".")
        node = d
        for p in path:
            node = node[p]
        if last not in node:
            raise ValueError(f"--set {key}: no such key")
        node[last] = tomllib.loads(f"v = {val}")["v"]
    return d


def load(path, cls, sets=()):
    """Recipe file -> CLS. The file's one table is named after CLS (train / draw)."""
    with open(path, "rb") as f:
        d = tomllib.load(f)
    name = cls.__name__.lower()
    return _build(cls, _set(d, sets)[name], f"{path}:{name}")


def as_dict(cfg):
    return dataclasses.asdict(cfg)


def diff(a, b, where=""):
    """-> ['key: old -> new', ...] between two as_dict()s."""
    out = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if isinstance(x, dict) and isinstance(y, dict):
            out += diff(x, y, f"{where}{k}.")
        elif x != y:
            out.append(f"{where}{k}: {x!r} -> {y!r}")
    return out

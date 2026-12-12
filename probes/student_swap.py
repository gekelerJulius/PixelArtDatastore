"""Where the trunk's 8 h -> 15 h pixel_ens regression (+0.073 paired, student-recipe-review.md) lives.

Each arm draws scene128 exactly as student_bench.py does (same prompts, same noise), from one checkpoint's raw
weights or either EDM2 average, or from two checkpoints split by noise level: HI's net for the steps above TAU and
LO's below. A regression made in the layout steps follows HI; one made in the detail steps follows LO. The raw and
sigma 0.05 arms say how far one checkpoint's draws move with the averaging alone, which is the noise any
checkpoint-to-checkpoint difference has to clear.

    env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/student_swap.py NAME=CKPT[:W][+CKPT[:W]@TAU] ...

GUIDE=CKPT[:W] replaces the unconditional branch with that weaker net's conditional one (autoguidance). CFG=1 draws without guidance, which leaves the unconditional branch out. W is raw, 0 (sigma_rel 0.05) or 1 (0.10, the default and student_bench's). Each arm lands in
scratchpad/student_bench/NAME/samples.npz for bench.py.
"""
import json
import os
import sys
import time

import numpy as np

ROOT, CFG = "scratchpad/student_bench", float(os.environ.get("CFG", "3"))
STEPS = int(os.environ.get("STEPS", "50"))  # an ADV run's path is ADV_STEPS long
GUIDE = os.environ.get("GUIDE", "")  # CKPT[:W]: autoguidance's weak net, which CFG's weight then scales
# TWO=T: lay each scene out at half its side, enlarge x2 NEAREST, noise to t=T and finish at full size (time-budget.md § A)
TWO = float(os.environ.get("TWO", "0"))
# START=NPZ:KEY: finish another model's scene128 draws from t=T_START instead (the gate before Iris KD: Iris lays out,
# the student draws the detail). The draws must be native size, in prompts order.
START, T_START = os.environ.get("START", ""), float(os.environ.get("T_START", "0.6"))
DG = os.environ.get("DG", "")  # W[:HEAD]: discriminator guidance at weight W (probes/dg.py; HEAD defaults to dg's)
FINISH = os.environ.get("FINISH") == "1"  # a DUO run's draws end as its rollouts do (student.duo_fake)
SEED = int(os.environ.get("SEED", 0))  # best_of_n draws N of these per prompt
BENCH = os.environ.get("BENCH", "scratchpad/scene128")  # pref128 reads the pref anneal on high-pref reals


def load(spec, dev):
    import torch
    from probes import student as s
    path, _, w = spec.partition(":")
    ck = torch.load(path, map_location=dev)
    rp = ck["net"].get("rp.2.weight")
    s.REG = int("reg_in.weight" in ck["net"])  # build() and generate() read it
    s.DEPTH = 1 + max(int(k.split(".")[1]) for k in ck["net"] if k.startswith("blocks."))  # a grown net (grow.py)
    net = s.build(rp.shape[0] if rp is not None else 0).to(dev).eval()
    net.load_state_dict(ck["net"])
    w = w or "1"
    if w != "raw":
        with torch.no_grad():
            for p, e in zip(net.parameters(), ck["ema"][int(w)]):
                p.copy_(e)
    return net, {"ckpt": path, "w": w, "step": ck["state"]["step"], "train_s": round(ck["state"]["train_s"])}


def text_path(bench):
    """BENCH's prompts' student text cache, shared with probes/student_eam.py's for the same prompts."""
    return f"{ROOT}/swap_text" + ("" if bench.endswith("scene128") else "_" + os.path.basename(bench))


def finish(ims, caps, dev):
    """uint8 draws -> the same snapped to the caption's colour budget and through deploy's finish. probes/student_eam.py
    draws its x1 through this too, so the reward head's fakes and EAM's on-policy draws are finished alike."""
    import torch
    from probes import student as s
    os.environ.setdefault("PRESET", "deploy")
    from probes import iris_palsample as ps
    u8 = [((s.snap(torch.from_numpy(a).to(dev).permute(2, 0, 1).float() / 127.5 - 1, ps.budget(c)) + 1) * 127.5)
          .round().byte().permute(1, 2, 0).cpu().numpy() for a, c in zip(ims, caps)]
    return [ps.finish(a, ps.DITHER_HOLD == "all" or ps.DITHER_HOLD == "1" and "dither" in c.lower())
            for a, c in zip(u8, caps)]


def main():
    import torch
    torch.set_float32_matmul_precision("high")
    from pad import util
    from probes import student as s
    dev = util.device(fallback=False)
    with open(f"{BENCH}/prompts.json") as fh:
        prompts = json.load(fh)
    tv, toff = s.text_cache([p[0] for p in prompts], text_path(BENCH))
    jobs = []
    for k, (_, h, w) in enumerate(prompts):
        y = torch.from_numpy(np.asarray(tv[toff[k]:toff[k + 1]], np.float32))[None].to(dev).to(torch.bfloat16)
        jobs.append(((s.side(h), s.side(w)), (h, w), y, torch.ones(y.shape[:2], dtype=torch.bool, device=dev)))
    for arg in sys.argv[1:]:
        name, spec = arg.split("=", 1)
        hi, _, rest = spec.partition("+")
        lo, _, tau = rest.partition("@")
        net, cfg = load(hi, dev)
        lnet, lcfg = load(lo, dev) if lo else (None, None)
        gnet, gcfg = load(GUIDE, dev) if GUIDE else (None, None)
        dg = None
        if DG:
            from probes import dg as dgm
            w, _, hp = DG.partition(":")
            dg = (dgm.Head(hp or f"{dgm.OUT}/head.npz", dev), float(w))
        t0 = time.time()
        if START:
            f, _, key = START.partition(":")
            ims = s.generate(net, jobs, dev, steps=STEPS, cfg=CFG, guide=gnet, start=list(np.load(f, allow_pickle=True)[key]), t_start=T_START, seed=SEED)
        elif TWO:
            half = [((s.side(-(-h // 2)), s.side(-(-w // 2))), (-(-h // 2), -(-w // 2)), y, ym) for _, (h, w), y, ym in jobs]
            small = s.generate(net, half, dev, steps=STEPS, cfg=CFG, guide=gnet)
            big = [a.repeat(2, 0).repeat(2, 1)[:h, :w] for a, (_, (h, w), _, _) in zip(small, jobs)]
            ims = s.generate(net, jobs, dev, steps=STEPS, cfg=CFG, lo=lnet, tau=float(tau or 0), guide=gnet, start=big, t_start=TWO, seed=SEED)
        else:
            ims = s.generate(net, jobs, dev, steps=STEPS, cfg=CFG, lo=lnet, tau=float(tau or 0), guide=gnet, dg=dg, seed=SEED)
        if FINISH:
            ims = finish(ims, [p[0] for p in prompts], dev)
        cfg = {**cfg, "finish": FINISH, "lo": lcfg, "tau": float(tau or 0), "cfg": CFG, "guide": gcfg, "steps": STEPS, "t_size": s.T_SIZE, "two": TWO, "start": START, "t_start": T_START if START else None, "dg": DG, "seed": SEED}
        os.makedirs(f"{ROOT}/{name}", exist_ok=True)
        np.savez(f"{ROOT}/{name}/samples.npz", student=np.array(ims, dtype=object), cfg=json.dumps(cfg),
                 jobs=np.c_[np.arange(len(ims)), np.zeros(len(ims), int)])
        cfg["s_per_image"] = round((time.time() - t0) / len(ims), 2)  # the owner's draw budget: ~1 min ideal, 10 min cap
        print(name, json.dumps(cfg), flush=True)
        del net, lnet, gnet
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

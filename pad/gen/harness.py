"""The one training loop every trainer runs, so the run rules cannot be skipped (docs/rules/gpu.md). A trainer builds its
net, EMA and optimiser, and hands `run` a `step` and an `evaluate`; everything below is fixed, with no option to turn it off:

  * train time counts the `step` calls only; `last.pt` every 30 train-min, ALWAYS before an eval, written to a tmp file and
    renamed (a kill mid-write never costs the only checkpoint) and never with non-finite weights
  * the first eval at 30 train-min, then one each train-hour; a fresh run also evals at step 0, so a broken eval or sheet shows
    in minutes. The eval runs under no_grad and bf16, and an exception in it loses nothing: step 0 is fatal, later ones are
    logged and skipped, and two in a row stop the run
  * every eval returns a draw sheet (`Eval.sheet`, native-grid uint8 columns), written to OUT/sheet_<step>.png; an empty or
    ragged sheet fails the eval. The qualitative read of it goes in the docs log
  * OUT/stop: save `last.pt`, delete the file, exit without an eval (a stop costs seconds). Reaching `train_s`: save, a final eval
  * `best.pt` when `Eval.key` improves (lower is better); `last.pt` is rewritten after it so both carry the same `best`
  * a checkpoint is {net, ema, opt, step, t, best, best_key, recipe, harness, bests, stale}: net/ema/opt/step/t/best are what
    every reader of the older trainers' files already expects (`ema` has AveragedModel's `module.` prefix); the rest is
    additive. A resume with another `recipe` is refused; a file without one is taken with a note
  * the stall rule: an eval improves when any of `Eval.key` and `Eval.watch` beats its best by STALL_DELTA (lower is
    better); `stale` counts the evals since one did. Every eval appends a line to OUT/metrics.jsonl (pad/gen/jobs.py
    reads it for events and gates), and the log prints `stall: N evals without a new best` from 2 on

Log lines keep the format the watchers grep: `step N (x train-min): loss L`, the trainer's own `eval step ...` / `suite ...` lines
inside `evaluate`, and `done at step N, best K V`."""
import dataclasses
import datetime
import json
import os
import time
import traceback

import numpy as np

# train seconds between last.pt saves (the 30-minute clock). PAD_SAVE_S shortens it on a card that is often reclaimed:
# a Colab T4 lasted 45 min to 2 h, and each reclaim costs the train time since the last save
SAVE_S = int(os.environ.get("PAD_SAVE_S", 1800))
EVAL_FIRST = 1800  # the first eval, then one each EVAL_EVERY
EVAL_EVERY = 3600
FRAC = 0.0         # the running run's train time over its train_s, for a step() that anneals on it
SHEET_ROWS = 32    # rows of the sheet, laid out 8 high side by side
VERSION = 1        # stamped into every checkpoint the harness writes
STALL_DELTA = 3e-4  # a new best must beat the old one by this much (owner's stall rule, 2026-11-21)
PROBE_EVERY = 600   # train seconds between `probe` reads (run's flat)
PROBE_SPAN = 3600   # the probe's fit window: a plateau step needs this much train time at the current LR


@dataclasses.dataclass
class Eval:
    metrics: dict        # name -> float, for the log
    key: str             # the metric `best.pt` follows, lower is better
    sheet: dict          # column name -> list of (H, W, 3) uint8 arrays, one per row, the same length in every column
    watch: tuple = ()    # more metrics of the stall rule (lower is better): a new best on any of them is progress


def log_metrics(out, rec):
    """one line of OUT/metrics.jsonl: every eval's metrics, for gates, events and reports without parsing logs"""
    rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"), **rec,
           "metrics": {k: float(v) for k, v in rec["metrics"].items() if isinstance(v, (int, float, np.floating, np.integer))}}
    with open(f"{out}/metrics.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def tile(sheet, rows=SHEET_ROWS, block=8):
    """-> one (H, W, 3) uint8 image: the first `rows` rows of the columns, `block` rows high, blocks side by side, each cell padded
    with grey to the largest and scaled by a whole factor (nearest) so a 64 px window is readable"""
    cols = list(sheet.values())
    n = len(cols[0]) if cols else 0
    if not n or any(len(c) != n for c in cols):
        raise ValueError(f"the sheet needs equal, non-empty columns, got {[len(c) for c in cols]}")
    for c in cols:
        for a in c:
            if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
                raise ValueError(f"a sheet cell is (H, W, 3) uint8, got {a.dtype} {a.shape}")
    n = min(n, rows)
    h, w = max(a.shape[0] for c in cols for a in c[:n]), max(a.shape[1] for c in cols for a in c[:n])
    blocks = -(-n // block)
    s = int(np.clip(1600 // (blocks * len(cols) * w), 1, 4))
    out = np.full((block * h, blocks * len(cols) * w, 3), 128, np.uint8)
    for i in range(n):
        for j, c in enumerate(cols):
            y, x = (i % block) * h, ((i // block) * len(cols) + j) * w
            out[y:y + c[i].shape[0], x:x + c[i].shape[1]] = c[i][:h, :w]
    return out.repeat(s, 0).repeat(s, 1)


def write_sheet(out, e, step, tag=""):
    from PIL import Image
    path = f"{out}/sheet_{step}{tag}.png"
    Image.fromarray(tile(e.sheet)).save(path)
    print(f"sheet {path}  columns {' | '.join(e.sheet)}", flush=True)


def _save(path, net, ema, opt, step, t, best, best_key, recipe, bests=None, stale=0):
    import torch
    for p in list(net.parameters()) + list(ema.parameters()):
        if not torch.isfinite(p).all():
            raise SystemExit(f"non-finite weights at step {step}: not saving {path}, last.pt keeps the last good state")
    torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "t": t, "best": best,
                "best_key": best_key, "recipe": recipe, "harness": VERSION, "bests": bests or {}, "stale": stale}, path + ".tmp")
    os.replace(path + ".tmp", path)


def progress(bests, metrics, keys):
    """the stall rule: -> the keys whose value beats its best by STALL_DELTA; `bests` is updated in place for those (and
    set for keys seen the first time, which count as progress)"""
    better = [k for k in keys if k in metrics and metrics[k] < bests.get(k, float("inf")) - STALL_DELTA]
    bests.update({k: float(metrics[k]) for k in better})
    return better


def last_eval_s(out):
    """train seconds of the last scheduled eval in OUT/metrics.jsonl (tagged one-offs excluded), -1 if none"""
    try:
        with open(f"{out}/metrics.jsonl") as f:
            return max((json.loads(l)["train_min"] * 60 for l in f if l.strip() and not json.loads(l).get("tag")), default=-1)
    except FileNotFoundError:
        return -1


def recipe_diff(old, new, at=""):
    # a knob added since the checkpoint, at its off value (0, False, ""), is the run the checkpoint was; nested tables
    # (arch) are compared knob by knob, so the rule holds inside them too
    out = []
    for k in sorted(set(old) | set(new)):
        o, n = old.get(k), new.get(k)
        if isinstance(o, dict) and isinstance(n, dict):
            out += recipe_diff(o, n, f"{at}{k}.")
        elif o != n and (k in old or n):
            out.append(f"{at}{k}: checkpoint {o!r}, now {n!r}")
    return out


def _guarded(evaluate, out, step, t, net):
    """one eval: no_grad, bf16, then the net back in train mode; its sheet written. -> Eval, or raises"""
    import torch
    with torch.no_grad():
        e = evaluate(step, t)
    net.train()
    write_sheet(out, e, step)
    return e


def load_opt(opt, sd, net):
    """load an optimiser state; a fork may split the parent's one group into several (one3's head_lr): the moments then
    go to the same parameters by their place in net.parameters(), which the one group was built over"""
    if len(sd["param_groups"]) == len(opt.param_groups):
        return opt.load_state_dict(sd)
    assert len(sd["param_groups"]) == 1, "only a one-group parent splits"
    ps = list(net.parameters())
    for j, st in sd["state"].items():
        opt.state[ps[int(j)]] = {k: v.to(ps[int(j)].device) if hasattr(v, "to") else v for k, v in st.items()}


def run(out, train_s, recipe, net, ema, opt, *, step, evaluate, plateau=0.0, patience=2, probe=None, flat=0.0, init="",
        fork_eval=True):
    """step(i) -> loss tensor, one optimiser step (it calls ema.update_parameters itself); evaluate(step, train_seconds) -> Eval.
    Resumes OUT/last.pt, or starts fresh. Returns when stopped or `train_s` of train time is reached.
    plateau > 0: after `patience` evals without a new best (the stall rule) every LR is multiplied by it and the count
    restarts, so a stalled run steps down instead of ending (owner 2026-11-25). The LR lives in opt's state, so it
    survives a resume; the per-batch loss cannot drive it (it moves with each batch's mask ratio), the evals do.
    probe() -> float: the cheap tier (owner 2026-12-11), read every PROBE_EVERY train-s between the draw evals; with
    flat > 0 the held loss also drives the step instead (owner 2026-12-06). probe runs every PROBE_EVERY
    train-s (seconds: no draws, deterministic masks); once PROBE_SPAN train-s have run at the current LR, a line fit over
    the last PROBE_SPAN gives its fall an hour, and under flat of its value the LR steps by plateau. The draw evals then
    only pick best.pt. The fit restarts after a step and on a resume. Each read is a line of OUT/probe.jsonl.
    init: a checkpoint to fork when OUT has no last.pt: its weights, optimiser, step and train time go on under this recipe
    (a fork is a new run, so the recipe diff is printed, not refused) with a best of its own, read at once.
    fork_eval=False: until OUT logs its first scheduled eval, the parent's last scheduled point counts as read, so a
    fork that only changes the schedule (a decay tail) evals on the parent's clock, not at once on every new VM"""
    import torch
    from pad.util import amp_dtype
    global FRAC
    os.makedirs(out, exist_ok=True)
    dev = next(net.parameters()).device
    i, t, best, best_key, bests, stale, t_eval = 0, 0.0, 9e9, None, {}, 0, 0.0
    fork = bool(init) and not os.path.exists(f"{out}/last.pt")
    if fork:
        ck = torch.load(init, map_location=dev)
        print(f"fork of {init}:" + "".join(f"\n  {d}" for d in recipe_diff(ck.get("recipe", {}), recipe)), flush=True)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); load_opt(opt, ck["opt"], net)
        i, t = ck["step"], ck["t"]
    elif os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location=dev)
        if "recipe" not in ck:
            print(f"{out}/last.pt predates the harness: resuming it under this recipe, which its next save records", flush=True)
        elif d := recipe_diff(ck["recipe"], recipe):
            raise SystemExit(f"{out}/last.pt was trained under another recipe:\n  " + "\n  ".join(d))
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        i, t, best, best_key = ck["step"], ck["t"], ck["best"], ck.get("best_key")
        bests, stale = dict(ck.get("bests", {})), ck.get("stale", 0)
        if os.path.exists(f"{out}/best.pt"):  # the older trainers saved last.pt before updating best, so it can lag best.pt
            b = torch.load(f"{out}/best.pt", map_location="cpu")
            if b.get("best_key", best_key) == best_key:
                best = min(best, b["best"])
        if best_key and best < 9e9:
            bests.setdefault(best_key, best)  # a file from before `bests`: its one tracked best
    ck = b = None  # loaded onto the card: held for the whole run otherwise (~0.8 GB for one3's net, EMA and moments)
    save = lambda path="last.pt": _save(f"{out}/{path}", net, ema, opt, i, t, best, best_key, recipe, bests, stale)
    fails, loss = 0, None

    def do_eval():
        nonlocal best, best_key, fails, stale, t_eval
        save()
        t0 = time.time()
        try:
            e = _guarded(evaluate, out, i, t, net)
        except Exception:
            if i == 0 and t == 0:
                raise  # a fresh run's smoke test: fix the eval before spending hours
            fails += 1
            print(f"eval failed ({fails} in a row), training goes on from the saved last.pt:\n{traceback.format_exc()}", flush=True)
            if fails >= 2:
                raise SystemExit("two evals in a row failed")
            return
        fails = 0
        if e.key not in e.metrics:
            raise SystemExit(f"Eval.key {e.key!r} is not in its metrics {list(e.metrics)}")
        if best_key is None and best < 9e9:
            best_key = e.key  # a pre-harness file: its best was this run's metric
            bests.setdefault(best_key, best)  # else the first eval reads as a new best on the key
            save()
        if e.key != best_key:
            best, best_key = 9e9, e.key
        t_eval += time.time() - t0
        better = progress(bests, e.metrics, (e.key, *e.watch))
        stale = 0 if better else stale + 1
        if plateau and not flat and stale >= patience:
            for pg in opt.param_groups:
                pg["lr"] *= plateau
            print(f"plateau: {stale} evals without a new best, LR x{plateau} to {opt.param_groups[0]['lr']:.2e}", flush=True)
            stale = 0
        log_metrics(out, {"step": i, "train_min": round(t / 60, 1), "tag": "", "metrics": e.metrics, "key": e.key,
                          "new_best": better, "stale": stale, "eval_share": round(t_eval / max(t + t_eval, 1), 3)})
        print(f"progress: new best on {', '.join(better)}" if better else f"stall: {stale} evals without a new best on "
              f"{', '.join((e.key, *e.watch))}", flush=True)
        if e.metrics[e.key] < best:
            best = e.metrics[e.key]
            save("best.pt"); save()  # both carry the new best
        else:
            save()  # bests and stale

    hist = []  # (t, probe) at the current LR

    def do_probe():
        net_mode = ema.module.training
        with torch.no_grad(), torch.autocast(dev.type, amp_dtype(dev.type), enabled=dev.type == "cuda"):
            v = float(probe())
        ema.module.train(net_mode)
        hist.append((t, v))
        win = [(a, b) for a, b in hist if a >= t - PROBE_SPAN]
        fall = None
        if t - hist[0][0] >= PROBE_SPAN and len(win) >= 3:
            x, y = np.array(win).T
            fall = float(-np.polyfit(x, y, 1)[0] * 3600 / y.mean())
        lr = opt.param_groups[0]["lr"]
        with open(f"{out}/probe.jsonl", "a") as f:
            f.write(json.dumps({"step": i, "train_min": round(t / 60, 1), "held": v, "fall_h": fall, "lr": lr}) + "\n")
        print(f"probe step {i} ({t / 60:.1f} train-min): held {v:.4f}, fall "
              + ("-" if fall is None else f"{fall:.2%}") + f" an hour at LR {lr:.2e}", flush=True)
        if plateau and flat and fall is not None and fall < flat:
            for pg in opt.param_groups:
                pg["lr"] *= plateau
            print(f"plateau: held loss falls {fall:.2%} an hour, under {flat:.2%}: LR x{plateau} to "
                  f"{opt.param_groups[0]['lr']:.2e}", flush=True)
            hist[:] = [(t, v)]

    if i == 0 and t == 0:
        do_eval()
    next_probe = t + PROBE_EVERY
    done = min(last_eval_s(out), t)  # from the log, not t: a kill between an eval's save and its line would skip that eval
    if not fork_eval and init and done < 0:  # the parent's last scheduled point, EVAL_FIRST one of them, counts as read
        done = max(t // EVAL_EVERY * EVAL_EVERY, EVAL_FIRST if t >= EVAL_FIRST else -1)
    next_ev = EVAL_FIRST if done < EVAL_FIRST else (done // EVAL_EVERY + 1) * EVAL_EVERY
    last_save, run_loss = t, 0.0
    net.train()
    while True:
        t0 = time.time()
        loss = step(i)
        run_loss += loss.detach() if hasattr(loss, "detach") else loss  # on the card: no sync a step; the printed loss is the mean of the last 100 steps: one batch's is too noisy to read
        i += 1; t += time.time() - t0
        FRAC = t / train_s
        if i % 100 == 0:
            print(f"step {i} ({t / 60:.1f} train-min): loss {float(run_loss) / 100:.4f}", flush=True)
            run_loss = 0.0
        if os.path.exists(f"{out}/stop"):
            save(); os.remove(f"{out}/stop")
            print(f"done at step {i}, best {best_key} {best:.3f} (stopped)", flush=True)
            return
        if t >= train_s:
            do_eval()
            print(f"done at step {i}, best {best_key} {best:.3f}", flush=True)
            return
        if probe and t >= next_probe:
            do_probe(); next_probe = t + PROBE_EVERY
        if t >= next_ev:
            do_eval(); last_save = t
            next_ev = (t // EVAL_EVERY + 1) * EVAL_EVERY
        elif t - last_save >= SAVE_S:
            save(); last_save = t


def eval_once(out, evaluate, step, t, tag):
    """EVAL_ONLY: one eval of the weights the trainer loaded, its sheet tagged, nothing else written"""
    import torch
    with torch.no_grad():
        e = evaluate(step, t)
    write_sheet(out, e, step, f"_{tag}")
    log_metrics(out, {"step": step, "train_min": round(t / 60, 1), "tag": tag, "metrics": e.metrics, "key": e.key})
    return e

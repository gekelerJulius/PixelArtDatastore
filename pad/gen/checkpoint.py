"""What a training run writes to its --out directory, and the one rule a resume obeys: the recipe in the checkpoint
is the recipe of the run. duo6 lost duo5's recipe for hours because nothing compared them.

  last.pt      everything to resume: "lora" (the EMA, which every reader samples), "lora_raw" (the live weights the
               optimiser resumes on), optimisers, critics, palette head, state, config. Overwritten each EVAL_S.
  best.pt      the same, when the held-out score improved
  s{h}h.pt     the EMA and state alone, once per hour of train time, so one long run benches at every length
  crit_{h}h.pt the critics alone at each run's end, so duo_cycle.py can ask whether a later critic forgot a tell"""
import os

from pad.gen import config


def save(path, names, lora, ema, opt, state, critics, head, t):
    import torch
    torch.save({"lora": dict(zip(names, (e.clone() for e in ema))),
                "lora_raw": {n: p.detach() for n, p in zip(names, lora)},
                "opt": opt.state_dict(), "state": state, **critics.state_dict(),
                "palhead": head.net.state_dict(), "p_opt": head.opt.state_dict(),
                "config": config.as_dict(t)}, path)


def save_ema(path, names, ema, state):
    import torch
    torch.save({"lora": dict(zip(names, (e.clone() for e in ema))), "state": state}, path)


def resume(out, t):
    """-> OUT/last.pt, or None for a fresh run. Refuses one written under another recipe; one from before recipes
    existed (no "config") is taken with a note, and its next save carries T's."""
    import torch
    path = f"{out}/last.pt"
    if not os.path.exists(path):
        return None
    ck = torch.load(path)
    if "config" not in ck:
        print(f"{path} predates recipes: resuming it under this recipe, which its next save records", flush=True)
    elif d := config.diff(ck["config"], config.as_dict(t)):
        raise SystemExit(f"{path} was trained under another recipe:\n  " + "\n  ".join(d)
                         + "\nresume with the recipe it names, or start a new --out")
    return ck

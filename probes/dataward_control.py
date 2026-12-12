"""todo/190: the positive control for the data-ward test. The critic gradient, O1 and O3 all failed it, so the test
has to show it can pass at all.

Turbo's own SDEdit rendition of each scene128 real (scratchpad/turbo_sdedit.sh: the real noised to 0.625, one Turbo
call, deploy's finish) is a draw-like image whose data-ward direction is known: real - rendition. That direction
goes through probes/dmd_dataward.judge at the same RMS sizes, against the same random and 4x4 low-pass controls. If it
gains after the re-finish, the test can see a data-ward step and the red verdicts stand. If it does not, the test is
blind at these sizes. Its fine share also says whether a true data direction is itself mostly finer than 4x4, which
is the criterion the critic gradient's 0.86 was read against.
  ./gpu-job.sh wardctl env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/dataward_control.py"""
import json
import os
import pickle

import numpy as np
import torch

from probes import dmd_dataward as dw

SDE = os.environ.get("SDE", "scratchpad/iris_palsample/s128_turbo_sde/samples.npz")
N = int(os.environ.get("N", "32"))


def main():
    reals = [r[1][..., :3] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    z = np.load(SDE, allow_pickle=True)
    by = {int(p): np.asarray(a)[..., :3] for (p, s), a in zip(z["jobs"][:, :2], z["pal"]) if s == 0}
    caps = [p[0] if isinstance(p, list) else p for p in json.load(open(dw.PROMPTS))]
    ids = list(range(0, 128, 128 // N))[:N]
    ims = [by[i] for i in range(128)]

    def disp(a):
        return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 127.5 - 1

    out = {i: {"oracle": disp(reals[i]) - disp(ims[i])} for i in ids}
    rms = [float(d["oracle"].pow(2).mean().sqrt()) * 127.5 for d in out.values()]
    print(f"real - rendition RMS /255: median {np.median(rms):.1f}, range {min(rms):.1f}-{max(rms):.1f}", flush=True)

    from pad.gen import reward
    E = torch.from_numpy(reward.text(caps))
    f = reward.Feats("cuda")
    h = reward._head()()
    h.load_state_dict(torch.load("scratchpad/eam_reward/head_fakes_sduo4h2.pt")["head"])
    h = h.cuda().requires_grad_(False)
    with torch.no_grad():
        gap = [float(h(*f([disp(reals[i]).cuda()]), E[i][None].cuda())[0])
               - float(h(*f([disp(ims[i]).cuda()]), E[i][None].cuda())[0]) for i in ids]
    print(f"head: real - rendition {np.mean(gap):+.2f} (the whole step, for scale)", flush=True)
    del f, h
    torch.cuda.empty_cache()
    dw.OUT = os.environ.get("OUT", "scratchpad/dataward_control")
    dw.judge(ims, caps, out)
    print("CONTROL DONE")


if __name__ == "__main__":
    main()

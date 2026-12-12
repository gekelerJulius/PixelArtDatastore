# The AR scene prior's LR cooldown (learning 50: cooling A bought 0.52 DINO; arp3 was trained at constant LR). Resumes a
# prior_ar run's last.pt into a new PRIOR_OUT and decays the LR linearly from 3e-4 to 0 over COOL steps, prior_ar's own
# loop and evals otherwise. prior_ar.py stays as it is: this wraps the harness.run it calls.
#   INIT=scratchpad/arp3 PRIOR_OUT=scratchpad/arp3c ORDER=pal TRAIN_S=9000 COOL=35000 .venv/bin/python probes/palette/prior_ar_cool.py
import os
import shutil
import sys

sys.path[:0] = [".", "probes/palette"]


def main():
    import torch
    import prior_ar
    from pad.gen import harness
    init, out, n = os.environ["INIT"], os.environ["PRIOR_OUT"], int(os.environ["COOL"])
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{init}/last.pt", map_location="cpu")
        ck["recipe"]["COOL"] = n
        torch.save(ck, f"{out}/last.pt")
        b = torch.load(f"{init}/best.pt", map_location="cpu")
        b["recipe"]["COOL"] = n
        torch.save(b, f"{out}/best.pt")
        shutil.copy(f"{init}/metrics.jsonl", out)  # its evals are done: the next is the final one
    run = harness.run

    def cooled(o, train_s, recipe, net, ema, opt, *, step, evaluate):
        start = torch.load(f"{init}/last.pt", map_location="cpu")["step"]  # the cooldown's step 0, fixed across resumes

        def s(i):
            for gr in opt.param_groups:
                gr["lr"] = 3e-4 * max(0.0, 1 - (i - start) / n)
            return step(i)
        return run(o, train_s, {**recipe, "COOL": n}, net, ema, opt, step=s, evaluate=evaluate)

    harness.run = cooled
    prior_ar.main()


if __name__ == "__main__":
    main()

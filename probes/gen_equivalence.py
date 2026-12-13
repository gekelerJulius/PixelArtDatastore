"""The cutover's proof that pad.gen.train is iris_caption.py's trainer: both resume a copy of one last.pt and run
STEPS steps, and every F.mse_loss value they compute is written to OUT/<which>.json in call order. A step's flow loss
is computed on the weights every earlier step left (LoRA, critics, palette head, the pull through all three), so
equal sequences mean equal training.

  python probes/gen_equivalence.py old|new CKPT OUT   one side; run under gpu-job.sh, one at a time
  python probes/gen_equivalence.py compare OUT                         max |old - new| over the shared prefix

`old` takes duo6.sh's L-arm environment (scratchpad/duo6.sh train()); `new` takes recipes/duo6.toml."""
import json
import os
import shutil
import sys

STEPS = 12
OLD_ENV = ("MIN_SIDE=128 MAX_SIDE=512 IRIS_K=2 PAL_HEAD=1 ADT_DEPLOY=1 ADT_CFG=3 ADT_STYLE=6 W_NEAR=0.3 CHUNK=1024 "
           "W_SIG=1.0 W_PIX=2.0 W_COL=1.0 W_FULL=1.0 PULL_CROPS=1 NCOL_CAP=128 T_FIT=0.5 T_FREEZE=0.1 GIVEN_REFINE=lloyd "
           "HOLD=scratchpad/scene128/real_ids.json ROT=0 EMA=0.999 T_MU=1.0 PLAN=0.5 MAX_SKIP=1000 DUO=1 W_TXT=0.3 "
           "W_MAT=0.3 PIX_NET=resnet18.tv_in1k QUANT=int8 ADT_K=2 ADT_DWARM=200 "
           "WARM=scratchpad/iris_scene_k2_ddo/last.pt TRAIN_S=10000000")


class Done(BaseException):  # not an Exception, so no handler in either trainer swallows it
    pass


def record(path, n_train):
    """Patch F.mse_loss to log every value; stop after N_TRAIN calls with a grad (the steps' flow losses)."""
    import torch
    import torch.nn.functional as F
    mse, got = F.mse_loss, []

    def logged(a, b, *k, **kw):
        out = mse(a, b, *k, **kw)
        got.append([bool(out.requires_grad), float(out.detach())])
        with open(path, "w") as f:
            json.dump(got, f)
        if sum(g for g, _ in got) >= n_train:
            raise Done
        return out
    F.mse_loss = torch.nn.functional.mse_loss = logged


def main():
    which = sys.argv[1]
    if which == "compare":
        old, new = (json.load(open(f"{sys.argv[2]}/{w}.json")) for w in ("old", "new"))
        n = min(len(old), len(new))
        d = [abs(a[1] - b[1]) for a, b in zip(old[:n], new[:n])]
        same = all(a[0] == b[0] for a, b in zip(old[:n], new[:n]))
        print(f"{len(old)} old / {len(new)} new calls, grad pattern equal {same}, max |diff| {max(d):.3g}")
        for i, (a, b) in enumerate(zip(old[:n], new[:n])):
            print(i, a, b)
        return
    ck, out = sys.argv[2], sys.argv[3]
    run = f"{out}/{which}"
    os.makedirs(run, exist_ok=True)
    shutil.copy(ck, f"{run}/last.pt")
    record(f"{out}/{which}.json", STEPS)
    try:
        if which == "old":
            import runpy
            for kv in OLD_ENV.split():
                k, v = kv.split("=", 1)
                os.environ[k] = v
            os.environ["IRIS_CAPTION_OUT"] = run
            sys.argv = ["probes/iris_caption.py"]
            runpy.run_path("probes/iris_caption.py", run_name="__main__")
        else:
            from pad.gen import config, train
            t = config.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../pad/gen/recipes/duo6.toml"), config.Train)
            train.train(t, run, 10_000)
    except Done:
        print(f"{which}: stopped after {STEPS} flow losses", flush=True)


if __name__ == "__main__":
    main()

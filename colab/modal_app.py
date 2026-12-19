"""Modal backend: a run on a Modal GPU, its data staged from HF once onto a volume, controlled over plain HTTPS.
This container's proxy carries no gRPC, which the modal client speaks, so control goes through a web endpoint (ctl)
that modal_ctl.py posts JSON to, with its key as a bearer token (Modal secret pad-ctl, PAD_CTL_KEY). The app is deployed
by .github/workflows/modal-deploy.yml. Ops:
  stage   {commit, env}: hf_sign.py + hf_stage.sh onto the volume pad-data, on CPU; env gives SKIP. No run files:
          train pulls those fresh. Once per data version.
  launch  {commit, run, gpu, env, pull, hours}: train() on that card. The code is the commit's GitHub tarball, the
          data the volume's copy put on local disk, the run files PULL (patterns on pad-runs) fresh from HF. The run
          script (RUN, the Colab one: its evals inline) writes OUT, synced to HF every few minutes and at the end.
  status  {}: each call's state and the jobs' last report.   stop {}: OUT/stop, a save and a clean end.
  cancel  {}: kills the calls (loses up to PAD_SAVE_S of training).
Billing ends with the call: train returns when the run script does, or asks it to stop at HOURS."""
import hmac, os, subprocess, time
import modal
from fastapi import Request
app = modal.App("pad")
vol = modal.Volume.from_name("pad-data", create_if_missing=True)
state = modal.Dict.from_name("pad-state", create_if_missing=True)
hf, ctl_key = modal.Secret.from_name("hf"), modal.Secret.from_name("pad-ctl")
REPO, RUNS, RUN = "gekelerJulius/PixelArtDatastore", "slasher366/pad-runs", "one3_pyr13_colab"
# Colab's base packages plus hf_stage.sh's list, so the stage's pip line finds everything in place
img = (modal.Image.debian_slim(python_version="3.12").apt_install("zstd", "curl", "git")
       .pip_install("torch==2.15.0", "torchvision", "numpy", "scipy", "pandas", "pillow", "matplotlib", "requests",
                    "huggingface_hub", "safetensors", "tqdm", "accelerate", "transformers==5.17.0",
                    "scikit-learn==1.9.0", "lightgbm==4.7.0", "joblib==1.6.0", "pytest", "pgvector",
                    "psycopg[binary]", "sqlalchemy", "alembic", "imagehash", "einops", "timm", "open-clip-torch",
                    "kornia", "scikit-image", "prdc", "zstandard", "faiss-cpu", "loky", "psutil", "numba",
                    "opencv-python-headless", "omegaconf"))
web = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")
def sh(c, t=None): return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
def code(commit, dest):
    """the commit's tree from GitHub (a public repo: no token) into DEST"""
    r = sh(f"rm -rf {dest} && mkdir -p {dest} && curl -sfL https://codeload.github.com/{REPO}/tar.gz/{commit} "
           f"| tar -xz --strip-components=1 -C {dest}", 600)
    if r.returncode: raise RuntimeError(f"code {commit}: {r.stderr[-300:]}")
def report(**kw): state["report"] = dict(state.get("report", {}), t=time.strftime("%m-%d %T"), **kw)
@app.function(image=img, volumes={"/vol": vol}, secrets=[hf], timeout=4 * 3600, cpu=8, memory=16384)
def stage(commit, env):
    """hf_stage.sh as on a Colab VM, its /content on the volume"""
    os.makedirs("/vol/content", exist_ok=True)
    if not os.path.islink("/content"): os.symlink("/vol/content", "/content")
    sh("rm -rf /content/dl /content/v3 /content/stage.log /content/dl_fail.txt")  # a repeat stages afresh
    code(commit, "/content/PixelArtDatastore")
    sh("tar -czf /content/code.tgz -C /content/PixelArtDatastore .")
    e = dict(os.environ, **env, ONLY="no-runs/")  # no run files: train pulls its own from HF
    r = subprocess.run("python /content/PixelArtDatastore/colab/hf_sign.py /content", shell=True, env=e,
                       capture_output=True, text=True, timeout=1800)
    report(stage="signed: " + (r.stdout + r.stderr).strip()[-200:])
    sh("cp /content/PixelArtDatastore/colab/hf_stage.sh /content/stage.sh && bash /content/stage.sh", 3 * 3600)
    log = open("/content/stage.log").read()
    vol.commit()
    report(stage=log.strip().splitlines()[-1])
    return log
def listing(d):
    rows = {}
    for root, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".tmp") or f.startswith("snap_"): continue  # a save mid-write, an eval's copy
            p = os.path.join(root, f)
            try: st = os.stat(p)
            except FileNotFoundError: continue
            rows[os.path.relpath(p, d)] = (st.st_size, st.st_mtime)
    return rows
def sync(od, out, base, commit_fn):
    """-> (new base, files changed but not sent). A file written in the last 20 s waits a round"""
    from huggingface_hub import CommitOperationAdd
    ch = {p: v for p, v in listing(od).items() if base.get(p) != v}
    ready = {p: v for p, v in ch.items() if time.time() - v[1] > 20}
    if ready and commit_fn([CommitOperationAdd(f"{RUN}/{out}/{p}", f"{od}/{p}") for p in ready],
                           lambda *a: report(sync=" ".join(map(str, a)))):
        report(sync=f"{len(ready)} files"); return {**base, **ready}, len(ch) - len(ready)
    return base, len(ch)
@app.function(image=img, volumes={"/vol": vol}, secrets=[hf], timeout=24 * 3600, gpu="T4", cpu=8, memory=32768,
              ephemeral_disk=200 * 1024)
def train(commit, run, out, env, pull, hours):
    import sys
    from huggingface_hub import snapshot_download
    t0, B = time.time(), "/content"
    os.makedirs(B, exist_ok=True); report(train=f"start {out} on {commit[:8]}")
    vol.reload()
    if "DONE" not in open("/vol/content/stage.log").read(): raise RuntimeError("the volume is not staged")
    # onto local disk: the trainer reads the data at random, and the volume is a network mount
    sh(f"cp -r /vol/content/v3 /vol/content/hf /vol/content/store /vol/content/stage.log {B}/", 3600)
    repo = f"{B}/PixelArtDatastore"; code(commit, repo)
    sh(f"mkdir -p {repo}/scratchpad && ln -sfn {B}/v3 {repo}/scratchpad/v3 && "
       f"cp /vol/content/dl/data/pref_head.pkl {repo}/scratchpad/")
    snapshot_download(RUNS, allow_patterns=pull, local_dir=f"{B}/mirror/runs", token=os.environ["HF_TOKEN"])
    report(train=f"staged in {(time.time() - t0) / 60:.0f} min")
    sys.path.insert(0, f"{repo}/colab"); from hf_push import commit as hf_commit
    od = f"{B}/mirror/runs/{RUN}/{out}"; os.makedirs(od, exist_ok=True)
    base = listing(od)  # what HF has already
    sh(f"cp {repo}/colab/{run} {B}/{run} && chmod +x {B}/{run}")
    state["stop"] = False; stop_at = time.time() + hours * 3600
    p = subprocess.Popen(f"cd {B} && {B}/{run} > {B}/run.out 2>&1", shell=True,
                         env=dict(os.environ, D=f"{B}/mirror", PAD_SAVE_S="900", **env))
    while p.poll() is None:
        if (state.get("stop") or time.time() > stop_at) and not os.path.exists(f"{od}/stop"):
            open(f"{od}/stop", "w").close(); report(train="stop asked")
        base, _ = sync(od, out, base, hf_commit)
        st = sh(f"grep -o 'step [0-9]* ([0-9.]* train-min)' {B}/main.log | tail -1; tail -2 {B}/run.log").stdout
        report(train=st.replace("\n", " | ").strip()[-300:], hours=f"{(time.time() - t0) / 3600:.2f}")
        time.sleep(300)
    sh(f"mkdir -p {od}/logs && cp {B}/*.log {B}/run.out {B}/gpu.csv {od}/logs/")
    for _ in range(8):  # the last save, the logs and the evals reach HF before the container goes
        time.sleep(25); base, left = sync(od, out, base, hf_commit)
        if not left: break
    report(train=f"END rc {p.returncode}" + (f", {left} files unsynced" if left else ""))
    return p.returncode
async def call_state(i):
    try: return f"done: {str(await modal.FunctionCall.from_id(i).get.aio(timeout=0))[-300:]}"
    except (TimeoutError, modal.exception.TimeoutError): return "running"
    except Exception as e: return f"failed: {e!r}"[:400]
@app.function(image=web, secrets=[ctl_key])
@modal.fastapi_endpoint(method="POST")
async def ctl(req: Request):
    if not hmac.compare_digest(req.headers.get("authorization", ""), f"Bearer {os.environ['PAD_CTL_KEY']}"):
        return {"error": "unauthorized"}
    b, calls = await req.json(), await state.get.aio("calls", {})
    op = b.get("op")
    if op == "stage":
        c = await stage.spawn.aio(b["commit"], b.get("env", {}))
    elif op == "launch":
        if "train" in calls and await call_state(calls["train"]) == "running":
            return {"error": "a train call is running"}  # one run at a time: two would write the same OUT
        f = train.with_options(gpu=b.get("gpu", "T4"))
        c = await f.spawn.aio(b["commit"], b["run"], b["out"], b.get("env", {}), b.get("pull", [f"{RUN}/{b['out']}/*"]),
                              float(b.get("hours", 23)))
    elif op == "stop":
        await state.put.aio("stop", True); return {"ok": "stop asked"}
    elif op == "cancel":
        for i in calls.values(): await modal.FunctionCall.from_id(i).cancel.aio()
        return {"ok": "cancelled", "calls": calls}
    elif op == "status":
        return {"calls": {k: [i, await call_state(i)] for k, i in calls.items()},
                "report": await state.get.aio("report", {})}
    else: return {"error": f"unknown op {op}"}
    await state.put.aio("calls", {**calls, ("train" if op == "launch" else op): c.object_id})
    return {"ok": op, "call": c.object_id}

"""The controller for a run on Kaggle's free T4 x 2, in sessions (kg_session.py): each one stages from HF as a Colab VM
does, trains on one card with its evals on the other for SESSION_H, and leaves the run folder as its output, which this
fetches and syncs to slasher366/pad-runs; the next session resumes the synced last.pt. A running Kaggle session can
not be reached (no exec, and its log comes only at the end), hence sessions rather than one long run: a session's
evals land when it ends. Signed links last an hour, so each session's input dataset (pad-train-in, private) is made
just before its push. Stops at the run's own end, after N sessions, or on two failed sessions in a row.
Env: KAGGLE_USERNAME, PAD_KG (the kaggle CLI), PAD_RUN (the run script), PAD_OUT (its folder under
one3_pyr13_colab), PAD_RECIPE and PAD_DRAW (GPU 1's evals), PAD_SESSION_H (4), PAD_EV_MIN (120), SKIP (hf_sign.py),
PAD_RUN_ENV (the run script's own variables, e.g. 'LEG=run5'), PAD_GATE_AT, PAD_GATE_BASE, PAD_GATE_MIN (the gate).
PAD_ATTACH=n picks up session n, already running, instead of pushing it (after this controller's VM restarted).
Usage: kg_ctl.py N"""
import glob, json, os, shutil, subprocess, sys, time
from huggingface_hub import CommitOperationAdd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from hf_push import commit
U, KG = os.environ["KAGGLE_USERNAME"], os.environ.get("PAD_KG", "kaggle")
WORK = os.environ.get("PAD_HF_WORK", "/tmp/pad_hf") + "/kg"
RS, OUT = os.environ["PAD_RUN"], os.environ["PAD_OUT"]
DS, KN = f"{U}/pad-train-in", f"{U}/pad-train"
RUN = "one3_pyr13_colab"
def log(*a): print(time.strftime("%m-%d %T"), *a, flush=True)
def sh(c, t=900):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(c, 124, "", "timeout")
def kg(args, t=900):
    r = sh(f"{KG} {args}", t)
    return (r.stdout + r.stderr).replace(U, "USER")  # the account name stays out of the logs
def inputs(n):
    """the session's input dataset: fresh links, the committed code, the stage and run scripts, session.env"""
    d = f"{WORK}/in"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    log(sh(f"python3 {HERE}/hf_sign.py {d}", 900).stdout.strip())
    sh(f"git -C {HERE}/.. archive --format=tar.gz -o {d}/code.tgz HEAD")
    shutil.copy(f"{HERE}/hf_stage.sh", f"{d}/stage.sh"); shutil.copy(f"{HERE}/{RS}", f"{d}/{RS}")
    env = {"SESSION_H": os.environ.get("PAD_SESSION_H", "4"), "RUN": RS, "OUT": OUT, "EV_MIN": os.environ.get(
        "PAD_EV_MIN", "120"), "RECIPE": os.environ["PAD_RECIPE"], "DRAW": os.environ["PAD_DRAW"],
           "RUN_ENV": os.environ.get("PAD_RUN_ENV", ""), "GATE_MIN": os.environ.get("PAD_GATE_MIN", ""),
           "GATE_BASE": os.environ.get("PAD_GATE_BASE", ""),
           "GATE_AT": os.environ.get("PAD_GATE_AT", "0") if n == 1 else "0"}  # the gate in the leg's first session
    open(f"{d}/session.env", "w").write("".join(f"{k}={v}\n" for k, v in env.items()))
    json.dump({"title": "pad-train-in", "id": DS, "licenses": [{"name": "other"}]}, open(f"{d}/dataset-metadata.json", "w"))
    new = "have access" in kg(f"datasets status {DS}", 120)  # "You don't have access": none yet, the name is ours
    o = kg(f"datasets create -p {d}" if new else f"datasets version -p {d} -m session{n}", 1800).strip()
    log("dataset", o[-150:])
    if "being created" not in o: return False  # else the push mounts the last version, its links hours old
    time.sleep(30)
    for _ in range(60):  # ready before the push, or the kernel mounts the last version, links an hour old
        if "ready" in kg(f"datasets status {DS}", 120): return True
        time.sleep(20)
    return False
def push():
    d = f"{WORK}/kernel"; os.makedirs(d, exist_ok=True)
    shutil.copy(f"{HERE}/kg_session.py", f"{d}/kg_session.py")
    json.dump({"id": KN, "title": "pad-train", "code_file": "kg_session.py", "language": "python",
               "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
               "machine_shape": "NvidiaTeslaT4", "dataset_sources": [DS], "competition_sources": [],
               "kernel_sources": []}, open(f"{d}/kernel-metadata.json", "w"))
    o = kg(f"kernels push -p {d}"); log("push", o.strip()[-120:]); return "successfully" in o
def wait():
    while True:
        time.sleep(120)
        s = kg(f"kernels status {KN}", 120)
        for st in ("COMPLETE", "ERROR", "CANCEL"):
            if st in s: return st
def fetch_sync(n):
    """-> the session's main.log tail. Its run folder and logs to HF: RUN/OUT/..., the session logs under OUT/kg/<n>"""
    d = f"{WORK}/out{n}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    kg(f"kernels output {KN} -p {d} -o", 3600)
    ops = [CommitOperationAdd(f"{RUN}/{OUT}/kg/{n}/session.log", f) for f in glob.glob(f"{d}/*.log")[:1]]
    for f in glob.glob(f"{d}/out/**", recursive=True):
        if not os.path.isfile(f): continue
        rel = os.path.relpath(f, f"{d}/out")
        to = f"{RUN}/{rel}" if rel.startswith(OUT + "/") else f"{RUN}/{OUT}/kg/{n}/{rel}"
        ops.append(CommitOperationAdd(to, f))
    for k in range(4):
        if not ops or commit(ops, log): break
        time.sleep(300 * (k + 1))
    else: log("SYNC_FAILED: the session's output stays in", d)
    log("synced", len(ops), "files")
    m = f"{d}/out/main.log"
    return open(m).read()[-3000:] if os.path.exists(m) else ""
def main():
    n_max, fails = int(sys.argv[1]), 0
    n0 = int(os.environ.get("PAD_ATTACH", "0"))  # re-attach to session n0, already running, after this VM restarted
    for n in range(n0 or 1, n_max + 1):
        if n == n0: log("attach to the running session", n)
        elif not (inputs(n) and push()):
            fails += 1; log("session", n, "did not start")
            if fails >= 2: log("KG_STOP: two failed starts"); return
            continue
        st = wait(); log("session", n, st)
        tail = fetch_sync(n)
        if any("GATE_FAILED" in open(f).read() for f in glob.glob(f"{WORK}/out{n}/*.log")):
            log("KG_STOP: the gate failed (kg_session.py)"); return
        done = [l for l in tail.splitlines() if l.startswith("done at")]
        log("main.log:", " | ".join(l for l in tail.splitlines() if l.startswith(("eval", "done", "held")))[-600:])
        if done and "(stopped)" not in done[-1]: log("KG_RUN_END"); return
        fails = fails + 1 if not done else 0  # no "done at": the session failed before the trainer ended cleanly
        if fails >= 2: log("KG_STOP: two failed sessions"); return
    log("KG_SESSIONS_DONE")
if __name__ == "__main__":
    try: main()
    except BaseException as e: log("KG_CRASH", repr(e)[:300]); raise

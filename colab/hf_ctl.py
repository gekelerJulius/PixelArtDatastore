"""The controller for a reclaim-prone Colab run staged from HF (no Drive, no token on the VM). It runs on an L4 when it
can get one and a T4 otherwise. It syncs the run folder to slasher366/pad-runs every few minutes, and on a reclaim it
brings up a new runtime that resumes from the synced last.pt. While on a T4 it asks for an L4 every 30 min. Once an
L4 has staged, the next synced last.pt hands the run over: the T4 stops and the L4 resumes from that save. Every
runtime stops at the run's END, when the run dies, or when this controller exits.
Usage: hf_ctl.py BASE  |  hf_ctl.py --adopt SESSION GPU  (take over a runtime already staging or running)"""
import os, re, subprocess, sys, time
from huggingface_hub import HfApi, CommitOperationAdd
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("PAD_HF_WORK", "/tmp/pad_hf")  # code.tgz goes here; signed links and sync parts are written here
REPO, RUN = "slasher366/pad-runs", "one3_pyr13_colab"; M = f"/content/mirror/runs/{RUN}"
UPGRADE_S, STAGE_S = 1800, 4200
api = HfApi(token="proxy-injected"); env = dict(os.environ, PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring")
cur, gpu, cand, cand_t0, last_try, k = None, None, None, 0.0, 0.0, 0
def log(*a): print(time.strftime("%m-%d %T"), *a, flush=True)
def sh(cmd, t=600):
    try: return subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True, timeout=t)
    except subprocess.TimeoutExpired:  # a hung CLI call is a failed call, never a crash that stops the run
        log("timeout:", cmd[:80]); return subprocess.CompletedProcess(cmd, 124, "", "timeout")
def ex(script, t=120, s=None):
    try: return subprocess.run(["timeout", str(t + 20), "colab", "exec", "-s", s or cur, "--timeout", str(t)],
                               input="%%bash\n" + script + "\ntrue\n", env=env, capture_output=True, text=True,
                               timeout=t + 30).stdout
    except subprocess.TimeoutExpired: return ""
def alive(s=None): return re.search(rf"\[{re.escape(s or cur)}\]", sh("colab sessions", 120).stdout) is not None
def stop(s):
    if s: log("stop", s, sh(f"colab stop -s {s}", 300).stdout.strip()[-80:])
def new(g):
    global k
    k += 1; name = f"{BASE}{g.lower()}{k}{int(time.time()) % 10000}"
    log("new", name); r = sh(f"timeout 300 colab new -s {name} --gpu {g}", 330); log(r.stdout.strip().splitlines()[-1:] or r.stderr[-200:])
    if alive(name): return name  # an L4 ask can hang for 15 min, hence the 300 s cap
    stop(name); return None  # a half-made assignment must not bill
def listing():
    out = ex(f"cd {M} 2>/dev/null && find . -type f -printf '%P %s %T@\\n'")
    rows = {}
    for l in out.splitlines():
        p = l.split()
        if len(p) == 3 and p[1].isdigit() and not p[0].endswith(".tmp"): rows[p[0]] = (int(p[1]), p[2])  # a save mid-write
    return rows
def fetch(remote, loc, size):
    """colab download goes through Jupyter's contents API, which holds the file in memory and answers 502 at about
    1.5 GB: a file over 400 MB is snapshotted and cut into 400 MB parts on the VM, fetched part by part, then joined"""
    if size <= 400_000_000:
        r = sh(f"timeout 900 colab download -s {cur} '{remote}' '{loc}'", 1000)
        return r.returncode == 0 and os.path.exists(loc) and os.path.getsize(loc) == size
    n = ex(f"rm -rf /content/xfer; mkdir -p /content/xfer && cp '{remote}' /content/xfer/f && cd /content/xfer && "
           f"split -b 400M -d -a 2 f p && rm f && ls p* | wc -l", 300).strip().split()
    if not n or not n[-1].isdigit(): return False
    with open(loc, "wb") as out:
        for i in range(int(n[-1])):
            part = f"{loc}.p{i:02d}"
            for attempt in range(4):
                r = sh(f"timeout 900 colab download -s {cur} /content/xfer/p{i:02d} '{part}'", 1000)
                if r.returncode == 0 and os.path.exists(part): break
                time.sleep(30 * 2 ** attempt)
            else: return False
            with open(part, "rb") as f: out.write(f.read())
            os.remove(part)
    ex("rm -rf /content/xfer")
    return os.path.getsize(loc) == size
def sync(base):
    """Sends what changed since `base` in one commit (HF allows 128 commits an hour). Returns the new base and
    whether last.pt went up"""
    now = listing()
    if not now: return base, False
    ch = [p for p, v in now.items() if base.get(p) != v]
    if not ch: return base, False
    ops, tmp = [], f"{WORK}/sync_tmp"
    for p in ch:
        loc = f"{tmp}/{p}"; os.makedirs(os.path.dirname(loc), exist_ok=True)
        if not fetch(f"{M}/{p}", loc, now[p][0]):
            log("sync miss", p); now[p] = base.get(p); continue  # mid-write or gone: next round
        ops.append(CommitOperationAdd(f"{RUN}/{p}", loc))
    if not ops: return {p: v for p, v in now.items() if v is not None}, False
    try:
        api.create_commit(REPO, operations=ops, commit_message=f"sync {len(ops)} files")
    except Exception as e:  # a 429 or a dropped connection: keep watching, the next round sends them again
        log("commit failed", str(e)[:200]); return base, False
    paths = [o.path_in_repo.split("/", 1)[1] for o in ops]
    try:
        if any(p.endswith(".pt") for p in paths): api.super_squash_history(REPO)  # old checkpoints out, or 100 GB fills
    except Exception as e: log("squash failed", str(e)[:200])
    log("synced", ", ".join(paths))
    for o in ops: os.remove(o.path_or_fileobj)
    return {p: v for p, v in now.items() if v is not None}, any(p.endswith("/last.pt") for p in paths)
def sign():
    os.makedirs(f"{WORK}/sig", exist_ok=True); log(sh(f"python3 {HERE}/hf_sign.py {WORK}/sig", 600).stdout.strip())
def provision(s):
    """Uploads what stage.sh needs and starts it, detached; stage_state() reads how it went"""
    sign()
    for f, to in [(f"{WORK}/code.tgz", "code.tgz"), (f"{HERE}/hf_stage.sh", "stage.sh"), (f"{HERE}/run13.sh", "run13.sh"),
                  (f"{WORK}/sig/urls.txt", "urls.txt"), (f"{WORK}/sig/small.tar", "small.tar")]:
        sh(f"timeout 600 colab upload -s {s} {f} /content/{to}", 700)
    ex("chmod +x /content/*.sh; setsid nohup /content/stage.sh > /content/stage.out 2>&1 < /dev/null &", s=s)
def stage_state(s):
    if not alive(s): return "GONE"
    o = ex("tail -1 /content/stage.log", s=s)
    return "DONE" if "DONE" in o else "FAILED" if "FAILED" in o else ""
def wait_stage(s):
    t0 = time.time()
    while time.time() - t0 < STAGE_S:
        st = stage_state(s)
        if st: return st == "DONE"
        time.sleep(60)
    log("stage timeout", s); return False
def running(s=None): return "RUNNING" in ex("pgrep -f pad.gen.one3 >/dev/null && echo RUNNING", s=s)
def launch(s):
    if running(s): log("already running on", s); return
    ex("cd /content; (D=/content/mirror PAD_SAVE_S=900 setsid nohup /content/run13.sh > /content/run13.out 2>&1 < /dev/null &)", s=s)
    time.sleep(90); log("launched on", s, ":", ex("tail -2 /content/run.log; pgrep -f pad.gen.one3 | head -1", s=s).strip())
def bringup():
    """L4 first, T4 if none, every 5 min until one stages; returns its listing"""
    global cur, gpu
    fails = 0
    while True:
        for g in ("L4", "T4"):
            s = new(g)
            if s: break
        else:
            log("no L4 or T4, retry in 5 min"); time.sleep(300); continue
        cur, gpu = s, g; provision(s)
        if wait_stage(s): break
        log("stage failed on", s); stop(s); cur = None; fails += 1
        if fails >= 3: raise SystemExit("STAGE_FAILED 3 times: needs a look")
        time.sleep(60)
    base = listing(); log("staged on", cur, gpu, ";", len(base), "run files"); launch(cur); return base
def refresh_runs(s):
    """Replaces the staged run folder on `s` with what pad-runs holds now (the T4's last save)"""
    sign()
    for f in ("urls.txt", "small.tar"): sh(f"timeout 600 colab upload -s {s} {WORK}/sig/{f} /content/{f}", 700)
    o = ex("cd /content && rm -rf dl2 && mkdir dl2 && tar -xf small.tar -C dl2 --wildcards 'runs/*' && "
           "grep '^runs/' urls.txt | xargs -n2 -P8 sh -c 'mkdir -p \"$(dirname /content/dl2/$0)\" && "
           "curl -sfL --retry 5 -o \"/content/dl2/$0\" \"$1\" || echo FAIL' && rm -rf mirror/runs && mv dl2/runs mirror/runs "
           "&& echo REFRESHED", 1200, s=s)
    return "REFRESHED" in o and "FAIL" not in o
def upgrade(base, pt_synced):
    """While on a T4: an L4 every 30 min; a staged one takes over at the next synced last.pt. Returns the base"""
    global cur, gpu, cand, cand_t0, last_try
    if cand is None:
        if time.time() - last_try < UPGRADE_S: return base
        last_try = time.time(); s = new("L4")
        if s: cand, cand_t0 = s, time.time(); provision(s); log("L4", s, "staging beside the T4")
        return base
    st = stage_state(cand)
    if st in ("GONE", "FAILED") or (not st and time.time() - cand_t0 > STAGE_S):
        log("L4 candidate", cand, st or "timeout"); stop(cand); cand = None; return base
    if st != "DONE" or not pt_synced: return base
    log("handover: last.pt is on HF, stopping the run on", cur)
    ex("pkill -f run13.sh; pkill -f pad.gen.one3; sleep 5", 60)
    base, _ = sync(base)  # the logs and metrics written since
    old = cur; stop(old)
    if not refresh_runs(cand):
        log("refresh failed on", cand, "; back to a T4 resume"); stop(cand); cand = None; return bringup()
    cur, gpu, cand = cand, "L4", None
    base = listing(); launch(cur); return base
def main():
    global cur, gpu, cand, BASE
    if "--adopt" in sys.argv:
        a = [x for x in sys.argv[1:] if not x.startswith("--")]; cur, gpu, BASE = a[0], a[1], "r"
        log("adopt", cur, gpu)
        if not running():
            if not wait_stage(cur): raise SystemExit("adopted runtime did not stage")
            base = listing(); launch(cur)
        else: base = listing()
    else: BASE = sys.argv[1]; base = bringup()
    dead = 0
    while True:
        time.sleep(180)
        if not alive():
            log("GONE:", cur, "reclaimed")
            if cand and stage_state(cand) in ("", "DONE") and wait_stage(cand):
                if refresh_runs(cand):
                    cur, gpu, cand = cand, "L4", None; base = listing(); launch(cur); dead = 0; continue
                stop(cand); cand = None
            base = bringup(); dead = 0; continue
        base, pt = sync(base)
        st = ex("grep -q END /content/run.log && echo RUN_END_SEEN; pgrep -f pad.gen.one3 >/dev/null && echo RUNNING; "
                "grep -o 'step [0-9]* ([0-9.]* train-min)' /content/main.log | tail -1")
        if "RUN_END_SEEN" in st: sync(base); log("RUN_END"); break
        dead = 0 if "RUNNING" in st else dead + 1
        log("tick", gpu, st.replace("\n", " ").strip())
        if dead >= 2: sync(base); log("RUN_DEAD: stopping"); break
        if gpu == "T4": base = upgrade(base, pt)
try: main()
except BaseException as e: log("CTL_CRASH", repr(e)[:300]); raise
finally:
    for s in (cur, cand): stop(s)  # never leave a runtime billing unwatched

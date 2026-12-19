"""One Kaggle session of a run staged from HF as a Colab VM is (hf_stage.sh, under /content, which Kaggle's image also
has), on Kaggle's free T4 x 2: the run script trains on GPU 0 with its draw evals switched off, and GPU 1 evals a copy of
last.pt every EV_MIN train-min (--eval-only, the same draws and suite) and reads its palette (words_pal.py), so the
trainer never stops for the ~30 min a cfg 2 eval costs a T4 (a fifth of a Colab session at one every 120 train-min).
At SESSION_H it asks the trainer to stop (OUT/stop: a save, no eval), lets a running eval finish, and leaves the run
folder and the logs in /kaggle/working, which kg_ctl.py fetches and syncs to HF; the next session resumes last.pt.
Its input dataset (kg_ctl.py) holds session.env, code.tgz, stage.sh, the run script, urls.txt and small.tar.
The contrastive terms' kill-gate (todo 222), with GATE_AT (train-min), GATE_BASE (the init checkpoint, under the run
mirror's one3_pyr13_colab) and GATE_MIN ('plan:0.05,pal0:0.02'): probes/palette/one3_front_gap.py reads the init
on GPU 1 while the trainer starts, then the first last.pt past GATE_AT, paired by row; if no state's change has its
lower 95% bound above its bar (what training alone moves it in as long), the trainer is stopped."""
import glob, json, os, shutil, subprocess, time
T0 = time.time()
IN = os.path.dirname(glob.glob("/kaggle/input/**/session.env", recursive=True)[0])
E = dict(l.rstrip("\n").split("=", 1) for l in open(f"{IN}/session.env") if "=" in l)
H, RS, EV = float(E["SESSION_H"]), E["RUN"], float(E.get("EV_MIN", 120)) * 60
GATE = float(E.get("GATE_AT") or 0) * 60
BAR = dict((k, float(v)) for k, v in (p.split(":") for p in E.get("GATE_MIN", "").split(",") if p))
OUT = f"/content/mirror/runs/one3_pyr13_colab/{E['OUT']}"
KO, PY = "/kaggle/working", "python"
def log(*a): print(time.strftime("%T"), f"[{(time.time() - T0) / 60:.0f} min]", *a, flush=True)
def sh(c, t=None, env=None): return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t, env=env)
# the eval numbers a watcher reads off `kaggle kernels logs -f`, since Kaggle releases output files only at the end
KEYS = ("cap_follow_top5", "cap_follow_top1", "cap_dino_fd32", "cap_clip_fd32", "cap_struct_auc", "cap_stroke_auc",
        "cap_stat_gap", "cap_colour_auc", "cap_taste_mean", "held_pix_ce", "held_pal_ce", "held_plan_ce")
def last_line(f, pat):
    try: return next((l.strip() for l in reversed(open(f).readlines()) if pat in l), "")
    except OSError: return ""
def finish(why):
    log("finish:", why)
    os.makedirs(f"{KO}/out", exist_ok=True)
    if os.path.isdir(OUT):  # the run folder without the eval copies
        shutil.copytree(OUT, f"{KO}/out/{E['OUT']}", dirs_exist_ok=True, ignore=shutil.ignore_patterns("snap_*.pt"))
    for f in glob.glob("/content/*.log") + glob.glob("/content/*.csv") + glob.glob("/content/*.out"):
        shutil.copy(f, f"{KO}/out/")
    raise SystemExit(0)
os.makedirs("/content", exist_ok=True)
for f in os.listdir(IN):
    if os.path.isdir(f"{IN}/{f}"):  # Kaggle unpacks an uploaded archive: small.tar arrives as small/, into place here
        src = f"{IN}/{f}/{f}" if os.path.isdir(f"{IN}/{f}/{f}") else f"{IN}/{f}"
        shutil.copytree(src, "/content/dl", dirs_exist_ok=True); log(f, "->", "/content/dl:", os.listdir("/content/dl"))
    else: shutil.copy(f"{IN}/{f}", "/content/")
sh("chmod +x /content/*.sh; /content/stage.sh")
st = open("/content/stage.log").read()
log("stage:", st.strip().splitlines()[-3:])
if "DONE" not in st: finish("stage failed")
# EVERY: the run script's train-min between draw evals, past any session: GPU 1 does them
tr = subprocess.Popen(f"cd /content && {E.get('RUN_ENV', '')} D=/content/mirror PAD_SAVE_S=900 CUDA_VISIBLE_DEVICES=0 EVERY=1000000 "
                      f"setsid /content/{RS} > /content/run.out 2>&1", shell=True)
R, DRAW = E["RECIPE"], E["DRAW"]
repo = "/content/PixelArtDatastore"; g1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1", HF_HUB_CACHE="/content/hf",
                                               HF_HUB_OFFLINE="1", PAD_STORE="/content/store")
nxt, job, seen = None, None, 0.0
def front_gap(ck, out, base=""):
    """-> {state: (change, lo, hi)} with BASE, else {}: one3_front_gap.py on GPU 1, its summary lines logged"""
    g = sh(f"cd {repo} && {PY} probes/palette/one3_front_gap.py {ck} --recipe {R} --out {out}"
           + (f" --base {base}" if base else "") + " 2>> /content/ev.log", 3600, g1)
    got = {}
    for l in g.stdout.splitlines():
        if "mean gap" in l or l.startswith("paired"): log("gate:", l)
        if l.startswith("paired change "):  # "paired change plan: +0.123 [+0.050, +0.190] against ..."
            k, v = l[len("paired change "):].split(":", 1)
            got[k] = tuple(float(x) for x in v.replace("[", " ").replace("]", " ").replace(",", " ").split()[:3])
    return got
gated = not (GATE and BAR and E.get("GATE_BASE"))
if not gated:
    front_gap(f"/content/mirror/runs/one3_pyr13_colab/{E['GATE_BASE']}", "/content/gate_base.json")
stop_at = T0 + H * 3600
while True:
    if job and job[0].poll() is not None:
        p, snap, m = job
        log(f"eval m{m} rc", p.returncode); job = None
        try: r = json.loads(last_line(f"{OUT}/ev/metrics.jsonl", f'"m{m}"'))["metrics"]
        except (ValueError, KeyError): r = {}
        log(f"eval m{m}:", " ".join(f"{k.removeprefix('cap_')} {r[k]:.3f}" for k in KEYS if k in r))
        if p.returncode == 0:  # g1 for its PAD_STORE: the noun head lives in the store
            sh(f"cd {repo} && {PY} probes/palette/words_pal.py {snap} --recipe {R} --first 256 "
               f"--out {OUT}/ev/pal_m{m}.json >> /content/ev.log 2>&1", 3600, g1)
        os.remove(snap)
    lp = f"{OUT}/last.pt"
    if job is None and os.path.exists(lp) and os.path.getmtime(lp) > seen and time.time() < stop_at:
        seen = os.path.getmtime(lp)
        log("train:", last_line("/content/main.log", "train-min): loss"))
        t = float(sh(f"{PY} -c \"import torch; print(torch.load('{lp}', map_location='cpu', weights_only=False)['t'])\"")
                  .stdout.strip() or "nan")
        if not gated and t >= GATE and os.path.exists("/content/gate_base.json"):  # GPU 1 free: gate, then evals
            gated, snap = True, f"{OUT}/snap_gate.pt"; shutil.copy(lp, snap); os.makedirs(f"{OUT}/ev", exist_ok=True)
            shutil.copy("/content/gate_base.json", f"{OUT}/ev/gate_base.json")
            got = front_gap(snap, f"{OUT}/ev/gate_m{int(t // 60)}.json", "/content/gate_base.json")
            os.remove(snap)
            if got and not any(got[k][1] > v for k, v in BAR.items() if k in got):
                log("GATE_FAILED: no gap widened past its bar", BAR, got, "- stopping the trainer")
                open(f"{OUT}/stop", "w").close()
            else: log("GATE_PASSED" if got else "GATE_UNREAD", got, BAR)
        if nxt is None: nxt = (t // EV + 1) * EV  # the first mark past the state the session came in with
        if t >= nxt:
            m = int(t // 60); snap = f"{OUT}/snap_{m}.pt"; shutil.copy(lp, snap)
            os.makedirs(f"{OUT}/ev", exist_ok=True)
            log(f"eval at {m} train-min")
            job = (subprocess.Popen(f"cd {repo} && {PY} -m pad.gen.one3 {R} --out {OUT}/ev --eval-only {snap} "
                                    f"--draw '{DRAW}' --tag m{m} >> /content/ev.log 2>&1", shell=True, env=g1), snap, m)
            nxt = (t // EV + 1) * EV
    if tr.poll() is not None and job is None: finish(f"run script ended rc {tr.returncode}")
    if time.time() >= stop_at and tr.poll() is None and not os.path.exists(f"{OUT}/stop"):
        log("session time: stopping the trainer"); open(f"{OUT}/stop", "w").close()
    if time.time() >= stop_at + 3600:  # a trainer or an eval that will not end: take what there is
        finish("overran")
    time.sleep(30)

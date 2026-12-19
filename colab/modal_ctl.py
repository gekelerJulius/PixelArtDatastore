"""Drives the Modal backend (modal_app.py) over its HTTPS endpoint. The key is never here: the proxy puts the saved
network secret into the Authorization header. Env: PAD_MODAL_URL (the ctl endpoint's address from the deploy).
Usage: modal_ctl.py status | stop | cancel
       modal_ctl.py stage [SKIP]
       modal_ctl.py launch RUN OUT GPU HOURS [PULL ...] [-e K=V ...]
The commit is this checkout's HEAD, which has to be pushed: the jobs fetch their code from GitHub."""
import json, os, subprocess, sys, requests
HERE = os.path.dirname(os.path.abspath(__file__))
def post(body):
    r = requests.post(os.environ["PAD_MODAL_URL"], json=body, timeout=120,
                      headers={"Authorization": "Bearer proxy-injected"})
    r.raise_for_status(); return r.json()
def head():
    c = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    br = subprocess.run(["git", "-C", HERE, "branch", "-r", "--contains", c], capture_output=True, text=True).stdout
    if not br.strip(): raise SystemExit(f"{c[:8]} is not pushed: the job could not fetch it")
    return c
def main(a):
    if a[0] in ("status", "stop", "cancel"): return post({"op": a[0]})
    if a[0] == "stage": return post({"op": "stage", "commit": head(), "env": {"SKIP": a[1]} if len(a) > 1 else {}})
    if a[0] == "launch":
        env = dict(x.split("=", 1) for x in a[a.index("-e") + 1:]) if "-e" in a else {}
        pos = a[1:a.index("-e")] if "-e" in a else a[1:]
        run, out, gpu, hours, pull = pos[0], pos[1], pos[2], float(pos[3]), pos[4:]
        b = {"op": "launch", "commit": head(), "run": run, "out": out, "gpu": gpu, "hours": hours, "env": env}
        return post({**b, "pull": pull} if pull else b)
    raise SystemExit(__doc__)
if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:] or ["status"]), indent=1))

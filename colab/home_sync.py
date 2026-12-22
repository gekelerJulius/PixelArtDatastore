"""Mirror a home-card run folder to pad-runs while it trains, so a cloud session can read its evals and resume it
elsewhere (todo 222 part 2): every 10 minutes the folder's small files (metrics.jsonl, probe.jsonl, sheets) and its
job logs, and last.pt once per CKPT_H hours, under one3_pyr13_colab/<DEST>. It ends once every job named in --until
has left the queue's running and queued states (pad/gen/jobs.py's state files), after a last sync.
Logged in with `hf auth login`, with a write token: pad-runs is private."""
import argparse
import glob
import json
import os
import time
from huggingface_hub import CommitOperationAdd, get_token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="the run folder, e.g. scratchpad/one3_words_deep/run")
    ap.add_argument("dest", help="under one3_pyr13_colab/ in pad-runs, e.g. words/deep")
    ap.add_argument("--until", nargs="+", required=True, help="queue job names")
    ap.add_argument("--ckpt-h", type=float, default=2.0)
    a = ap.parse_args()
    os.environ.setdefault("HF_TOKEN", get_token() or "")
    if not os.environ["HF_TOKEN"]:
        raise SystemExit("no Hugging Face login: run `hf auth login` with a write token")
    import hf_push  # reads HF_TOKEN at import
    log = lambda *x: print(time.strftime("%F %T"), *x, flush=True)
    sent, last_ck = {}, 0.0

    def live():
        st = [json.load(open(f"scratchpad/jobs/state/{n}.json")).get("status") if
              os.path.exists(f"scratchpad/jobs/state/{n}.json") else "queued" for n in a.until]
        return any(s in ("queued", "running", "paused") for s in st)

    def sync(final=False):
        nonlocal last_ck
        fs = [f for f in glob.glob(f"{a.out}/*") if os.path.isfile(f) and not f.endswith(".pt") and "stop" not in f]
        fs += [f"logs/pad-job-{n}.log" for n in a.until if os.path.exists(f"logs/pad-job-{n}.log")]
        ck = f"{a.out}/last.pt"
        if os.path.exists(ck) and (final or time.time() - last_ck > a.ckpt_h * 3600):
            fs.append(ck)
        new = [f for f in fs if sent.get(f) != os.path.getmtime(f)]
        ops = [CommitOperationAdd(f"one3_pyr13_colab/{a.dest}/{'logs/' if f.startswith('logs/') else ''}"
                                  f"{os.path.basename(f)}", f) for f in new]
        if ops and hf_push.commit(ops, log):
            sent.update({f: os.path.getmtime(f) for f in new})
            last_ck = time.time() if ck in new else last_ck
            log("synced", len(ops), "files", "with last.pt" if ck in new else "")

    while live():
        sync()
        time.sleep(600)
    sync(final=True)
    log("done: no job left in", a.until)


if __name__ == "__main__":
    main()

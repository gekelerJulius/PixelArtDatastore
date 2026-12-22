"""Bring Hugging Face's copy of what a words run needs onto the home box (todo 222 part 2), so the home card trains on
the very data and checkpoint the Kaggle and Colab legs did:
  * data v3, every file checked by sha256 against pad-data's manifest.txt; one that is missing or differs is fetched
    (its parts joined, the result checked) and the home copy moved aside to <name>.home-<date>, never deleted;
  * HF's caption cache v3/caps.npz, which the home copy predates, as v3/caps_hf.npz when its sha256 is not HF's:
    colab/home_deep.sh makes the run's caps.npz from it, with the home store's captions added or not
    (probes/palette/v3_store_caps.py);
  * a run checkpoint from pad-runs (--ckpt PATH_IN_REPO --to FILE), pref_head.pkl, and the public Qwen3 encoder.
crop_sig.npy and crop_done.npy are left alone: they are one3's SigLIP cache of window vectors, which a run fills as it
goes (Data.crop_sig), so the home copy may hold more than HF's and is as good.
Both repos are private: log in once with `hf auth login` (a read token is enough). Run from the repo root."""
import argparse
import datetime
import hashlib
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

DATA, RUNS = "slasher366/pad-data", "slasher366/pad-runs"
CACHES = {"v3/crop_sig.npy.zst", "v3/crop_done.npy"}


def sha256(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(bs):
            h.update(b)
    return h.hexdigest()


def same(p, size, sha):
    return os.path.exists(p) and os.path.getsize(p) == size and sha256(p) == sha


def fetch(api, tok, path, dest, size, sha, files, stage):
    """path's bytes (whole, or its .partNNN files in order) -> dest, checked; an existing dest is moved aside"""
    parts = sorted(f for f in files if f.startswith(path + ".part")) or [path]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda f: hf_hub_download(DATA, f, repo_type="dataset", token=tok, local_dir=stage), parts))
    new = dest + ".new"
    with open(new, "wb") as o:
        for g in got:  # one part at a time, each gone once appended: the disk holds the file once plus a part
            with open(g, "rb") as i:
                shutil.copyfileobj(i, o, 1 << 24)
            os.remove(g)
    if not same(new, size, sha):
        sys.exit(f"{path}: the fetched bytes do not match the manifest; left at {new}")
    if os.path.exists(dest):
        os.replace(dest, f"{dest}.home-{datetime.date.today():%Y%m%d}")
    os.replace(new, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default="scratchpad/v3")
    ap.add_argument("--ckpt", help="a file in pad-runs, e.g. one3_pyr13_colab/words/run4/last.pt")
    ap.add_argument("--to", help="where --ckpt goes")
    ap.add_argument("--check-only", action="store_true", help="report, fetch nothing")
    a = ap.parse_args()
    tok = os.environ.get("HF_TOKEN")  # unset: the login's token
    api = HfApi(token=tok)
    files = [f.path for f in api.list_repo_tree(DATA, repo_type="dataset", recursive=True) if hasattr(f, "size")]
    man = [l.split() for l in open(hf_hub_download(DATA, "manifest.txt", repo_type="dataset", token=tok))]
    caps = next(f for f in api.get_paths_info(DATA, ["v3/caps.npz"], repo_type="dataset"))
    want = [(p, int(n), s) for p, n, s in man if p not in CACHES] + [("v3/caps.npz", caps.size, caps.lfs.sha256)]
    os.makedirs(a.v3, exist_ok=True)
    dest = lambda p: os.path.join(a.v3, "caps_hf.npz" if p == "v3/caps.npz" else p.removeprefix("v3/"))
    with ThreadPoolExecutor(4) as ex:  # 60 GB of hashing: about a minute on an NVMe
        ok = list(ex.map(lambda w: same(dest(w[0]), w[1], w[2]), want))
    bad = [w for w, k in zip(want, ok) if not k]
    print(f"v3: {len(want) - len(bad)} of {len(want)} files match HF;", "to fetch:" if bad else "nothing to fetch",
          " ".join(f"{p} ({n / 1e9:.2f} GB)" for p, n, _ in bad), flush=True)
    if a.check_only:
        return
    stage = os.path.join(a.v3, ".hf_stage")
    for p, n, s in bad:
        fetch(api, tok, p, dest(p), n, s, files, stage)
        print("fetched", p, flush=True)
    shutil.rmtree(stage, ignore_errors=True)
    if not os.path.exists("scratchpad/pref_head.pkl"):  # the eval's taste head (cap_taste_mean)
        shutil.copy(hf_hub_download(DATA, "pref_head.pkl", repo_type="dataset", token=tok), "scratchpad/pref_head.pkl")
    if a.ckpt:
        info = next(f for f in api.get_paths_info(RUNS, [a.ckpt]))
        if not (os.path.exists(a.to) and os.path.getsize(a.to) == info.size and sha256(a.to) == info.lfs.sha256):
            os.makedirs(os.path.dirname(a.to) or ".", exist_ok=True)
            d = os.path.join(os.path.dirname(a.to) or ".", ".hf_stage")
            os.replace(hf_hub_download(RUNS, a.ckpt, token=tok, local_dir=d), a.to)
            shutil.rmtree(d, ignore_errors=True)
            if sha256(a.to) != info.lfs.sha256:
                sys.exit(f"{a.to}: not HF's bytes")
        print("checkpoint", a.ckpt, "->", a.to, flush=True)
    snapshot_download("Qwen/Qwen3-0.6B")  # the words path's encoder (pad.gen.words)
    print("ready", flush=True)


if __name__ == "__main__":
    main()

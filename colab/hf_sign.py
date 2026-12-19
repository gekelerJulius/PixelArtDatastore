"""Makes what a new VM needs to stage from HF without a token: urls.txt ("DEST URL SHA256", signed for an hour, the
large files, each with the sha256 HF holds for it, so the VM checks a file as it lands rather than in a pass after) and small.tar (the small files, which HF serves inline rather than by a signed redirect). DEST is under
/content/dl: data/<path> for pad-data, runs/<path> for pad-runs. Usage: sign.py OUTDIR"""
import io, os, sys, tarfile, requests
from huggingface_hub import HfApi
out = sys.argv[1]; api = HfApi(token="proxy-injected")
s = requests.Session()
urls, tar = [], tarfile.open(f"{out}/small.tar", "w")
for repo, rt, top, pre in [("slasher366/pad-data", "dataset", "data", "datasets/"), ("slasher366/pad-runs", "model", "runs", "")]:
    for f in api.list_repo_tree(repo, repo_type=rt, recursive=True):
        if not hasattr(f, "size") or f.path.startswith("test/") or f.path.startswith("."): continue
        # evalck/ holds checkpoints copied aside for re-evals: only an eval VM (ONLY=evalck/...) stages them, and
        # then none of the training run folder
        only = os.environ.get("ONLY")
        if top == "runs" and (not f.path.startswith(only) if only else f.path.startswith("evalck/")): continue
        u = f"https://huggingface.co/{pre}{repo}/resolve/main/{f.path}"
        r = s.get(u, allow_redirects=False)
        loc = r.headers.get("location", "")
        if r.status_code in (301, 302, 307) and loc.startswith("https://") and "huggingface.co" not in loc:
            sha = f.lfs.sha256 if getattr(f, "lfs", None) else "-"  # every redirected file is LFS; "-": unchecked
            urls.append(f"{top}/{f.path} {r.headers['location']} {sha}")
        elif r.status_code == 200:
            ti = tarfile.TarInfo(f"{top}/{f.path}"); ti.size = len(r.content); tar.addfile(ti, io.BytesIO(r.content))
        else: raise SystemExit(f"{u}: {r.status_code}")
tar.close(); open(f"{out}/urls.txt", "w").write("\n".join(urls) + "\n")
print(len(urls), "signed,", len(tarfile.open(f"{out}/small.tar").getnames()), "small")

"""One commit of run files to slasher366/pad-runs, the history squashed and the unreferenced checkpoints deleted after
any .pt: shared by the Colab controller (hf_ctl.py) and the Kaggle one (kg_ctl.py)."""
import os
from huggingface_hub import HfApi
REPO = "slasher366/pad-runs"
# here the proxy puts the token in; on Modal (modal_app.py) it is the hf secret
api = HfApi(token=os.environ.get("HF_TOKEN", "proxy-injected"))


def commit(ops, log):
    """-> True when OPS (CommitOperationAdd) went up. A 429 or a dropped connection is logged, not raised: the caller
    sends them again next round (HF allows 128 commits an hour)"""
    try:
        api.create_commit(REPO, operations=ops, commit_message=f"sync {len(ops)} files")
    except Exception as e:
        log("commit failed", str(e)[:200]); return False
    if any(o.path_in_repo.endswith(".pt") for o in ops):
        try:
            api.super_squash_history(REPO)
            # a squash only unreferences the old checkpoints: their LFS blobs keep counting against the 100 GB private
            # limit until deleted (it filled on 2026-12-17 with 49 old last.pt), so the unreferenced ones go too
            live = {f.lfs.sha256 for f in api.repo_info(REPO, files_metadata=True).siblings if f.lfs}
            old = [f for f in api.list_lfs_files(REPO) if f.file_oid not in live]
            if old: api.permanently_delete_lfs_files(REPO, old, rewrite_history=False)
        except Exception as e: log("squash failed", str(e)[:200])
    return True

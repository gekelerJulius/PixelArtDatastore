"""Download every arXiv id listed in papers/README.md that has no PDF in papers/pdf/ yet.

  .venv/bin/python papers/fetch.py

The PDFs are gitignored (JiT alone is 44 MB) and re-fetchable from the index, which is what is
committed. 3 s between requests is arXiv's rate guidance for bulk access.
"""
import re
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent


def main():
    ids = sorted(set(re.findall(r"\[(\d{4}\.\d{4,5})\]", (HERE / "README.md").read_text())))
    (HERE / "pdf").mkdir(exist_ok=True)
    todo = [i for i in ids if not (HERE / "pdf" / f"{i}.pdf").exists()]
    print(f"{len(ids)} listed, {len(todo)} to fetch", flush=True)
    failed = []
    with httpx.Client(follow_redirects=True, timeout=120) as c:
        for n, i in enumerate(todo):
            r = c.get(f"https://arxiv.org/pdf/{i}")
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                (HERE / "pdf" / f"{i}.pdf").write_bytes(r.content)
            else:
                failed.append(i)
            print(f"{n + 1}/{len(todo)} {i} {r.status_code} {len(r.content) >> 10} KiB", flush=True)
            time.sleep(3)
    if failed:
        sys.exit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()

"""Which caption part says the most about its own image (owner, 2026-11-03)? Before a training arm builds Iris'
captions from labelled parts with random drops, this asks each part, and two short mixes, how often its text finds its
own image among N pool images. CLIP B/32 reads both sides because the noun tags are a head on the stored SigLIP2 image
vector, so a SigLIP read would score the tags by construction.

CLIP truncates at 77 tokens, so a long florence2 is read on its first ~60 words and a mix is read on what fits. These
are lower bounds for the long parts, and the generator's own encoder has no such cap.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/caption_parts_retrieval.py
"""
import os
import random

import numpy as np

N = int(os.environ.get("N", 1000))


def main():
    from pad import db, nouns as nh, pg, suspects, util
    from probes.prompt_clip import boot, load, vecs
    conn = db.connect()
    got = conn.execute(f"""
        SELECT i.id, i.clean_path, q.text, f2.text, s.meta->>'title' FROM images i TABLESAMPLE SYSTEM (2) REPEATABLE (0)
        JOIN image_facts f ON f.image_id = i.id AND f.attr = 'pref_pred' AND f.conf >= 4.0
        JOIN captions q ON q.image_id = i.id AND q.model = 'qwen3-vl'
        JOIN captions f2 ON f2.image_id = i.id AND f2.model = 'florence2'
        JOIN image_side s ON s.image_id = i.id
        WHERE i.state = 'live' AND {pg.gate_sql()} AND i.was_lossy = false AND i.clean_path IS NOT NULL
          AND length(coalesce(s.meta->>'title', '')) > 2
          AND least(i.native_w, i.native_h) >= 128 AND greatest(i.native_w, i.native_h) <= 512""").fetchall()
    random.Random(0).shuffle(got)
    got = got[:N]
    V = suspects.fetch(conn, [r[0] for r in got])
    conn.close()
    got = [r for r in got if r[0] in V]
    tags = nh.tags(np.stack([np.asarray(V[r[0]], np.float32) for r in got]))
    title = [r[2].split("\n\n")[0] for r in got]
    author = [r[4].strip() for r in got]
    tagtxt = [f"It shows {', '.join(t)}." if t else "" for t in tags]
    parts = {
        "qwen title": title,
        "author title": author,
        "noun tags": tagtxt,
        "florence2": [" ".join(r[3].split()) for r in got],
        "qwen full": [" ".join(r[2].split()) for r in got],
        "title + tags": [f"{a} {b}" for a, b in zip(title, tagtxt)],
        "title + author": [f'{a} Title: "{b}"' for a, b in zip(title, author)],
    }
    R, _ = vecs([load(r[1]) for r in got], ["x"])
    n = len(got)
    print(f"{n} images; CLIP B/32 retrieval of the own image among {n}")
    hit = {}
    for k, txt in parts.items():
        T = vecs([load(got[0][1])], txt)[1]  # vecs wants an image; the text side is all this reads
        S = T @ R.T
        rank = (S > S[np.arange(n), np.arange(n)][:, None]).sum(1)
        hit[k] = (rank == 0).astype(float)
        r1, r10 = int((rank == 0).sum()), int((rank < 10).sum())
        lo, hi = util.ci(r1, n)
        lo10, hi10 = util.ci(r10, n)
        print(f"  {k:15s} R@1 {r1 / n:.3f} [{lo:.3f}, {hi:.3f}]  R@10 {r10 / n:.3f} [{lo10:.3f}, {hi10:.3f}]"
              f"  median rank {int(np.median(rank)) + 1}")
    for k in parts:
        if k != "qwen title":
            m, lo, hi = boot(hit[k] - hit["qwen title"])
            print(f"  {k:15s} - qwen title  R@1 {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()

"""What the GPU lane's backlog buys (§ 14iy): each expensive stage's pending
rows, split by the scene head, since only the scene model reads a paragraph.
The owner's whole-caption picks are `probes/merge_ablate.py picks`.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/backlog_readers.py
"""
from pad import db as dbmod, pipeline

STAGES = ("caption-qwen3-vl", "caption-florence2", "caption-wd-tagger", "align",
          "artist-focus", "neighbours", "attrs")


def main():
    db = dbmod.connect()
    sql = {name: s for name, _, s, _ in pipeline.STAGES}
    for name in STAGES:
        n, scene = db.execute(
            f"SELECT count(*), count(*) FILTER (WHERE i.scene_p >= 0.5)"
            f" FROM ({sql[name]}) x JOIN images i ON i.id = x.id").fetchone()
        print(f"{name:18} {n:>9,} pending, {scene:>9,} scene ({scene / max(n, 1):.1%})", flush=True)


if __name__ == "__main__":
    main()

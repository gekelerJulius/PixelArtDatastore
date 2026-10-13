import importlib.util
from pathlib import Path


def test_a_stop_is_not_a_chunk(tmp_path, monkeypatch):
    """An overnight stop read as one 28,792 s `medium` chunk and moved the
    stage from 1.1 to 14.2 s/1k (§ 14ii). A gap is a chunk only after a
    chunk, and only if some lane kept logging through it."""
    spec = importlib.util.spec_from_file_location(
        "vec_lane_suspects", Path(__file__).parent.parent / "probes" / "vec_lane_suspects.py")
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    log = tmp_path / "log"
    log.write_text("10:00:00  [vec] arrival: 10\n"
                   "10:00:30  [vec] suspects: 10\n"      # 30 s, back to back
                   + "".join(f"10:{m:02d}:00  [gpu] embed-image: 5\n" for m in (5, 10, 15, 20)) +
                   "10:20:30  [vec] suspects: 10\n"      # 20 min, the gpu lane spoke: a chunk
                   "23:00:00  [vec] medium: 10\n"        # nobody spoke: a stop
                   "23:00:05  [vec] idle: 0\n"
                   "23:01:10  [vec] reject: 10\n")       # after idle: unknown start
    monkeypatch.setattr(v, "LOG", log)
    assert list(v.chunks()) == [("arrival", 10, None), ("suspects", 10, 30),
                                ("suspects", 10, 1200), ("medium", 10, None),
                                ("idle", 0, None), ("reject", 10, None)]

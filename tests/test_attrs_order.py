"""The merge prompt lists this image's best-grounded source first."""
from pad import attrs

ROW = {"id": 1, "width": 64, "height": 64, "n_colors": 8, "pixel_scale": 1,
       "human_medium": None, "palette": ["#000"], "meta": None, "artist_text": None}


class FakeDB:
    """Answers build_prompt's three queries by which table they name."""

    def __init__(self, caps, cos):
        self.caps, self.cos = caps, cos

    def execute(self, sql, args=()):
        if "FROM captions" in sql:
            return self
        if "FROM align" in sql and "source='artist'" in sql.replace(" ", ""):
            return _One(None)
        return list(self.cos.items())

    def fetchall(self):
        return self.caps

    def fetchone(self):
        return None


class _One:
    def __init__(self, v):
        self.v = v

    def fetchone(self):
        return None if self.v is None else (self.v,)


def _order(cos):
    caps = [("florence2", "a red flower"), ("qwen3-vl", "a giant red eye")]
    p = attrs.build_prompt(FakeDB(caps, cos), ROW)
    body = p.split("Model descriptions", 1)[1]
    return [m for m in ("florence2", "qwen3-vl")
            if body.index(f"[{m}]") == min(body.index("[florence2]"), body.index("[qwen3-vl]"))]


def test_grounding_beats_the_static_rank():
    assert _order({"florence2": 0.2, "qwen3-vl": 0.05}) == ["florence2"]
    assert _order({"florence2": 0.05, "qwen3-vl": 0.2}) == ["qwen3-vl"]


def test_unscored_sources_keep_the_static_rank():
    # nothing aligned: the per-size prior decides, and it prefers qwen3-vl
    assert _order({}) == ["qwen3-vl"]

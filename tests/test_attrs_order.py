"""The merge prompt lists this image's best-grounded source first."""
from pad import attrs

ROW = {"id": 1, "width": 64, "height": 64, "n_colors": 8, "pixel_scale": 1,
       "human_medium": None, "alpha_ratio": 0.0, "palette": ["#000"], "meta": None, "artist_text": None}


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


def test_montage_layout_is_a_fact():
    """A GIF montage's geometry reaches the merge as a fact, and a sheet's too."""
    gif = {**ROW, "meta": {"grid": {"rows": 3, "cols": 4, "cells": 11, "cw": 8, "ch": 8}}}
    p = attrs.build_prompt(FakeDB([], {}), gif)
    assert "animated GIF shown as 11 keyframes" in p and "what changes" in p
    sheet = {**ROW, "meta": '{"grid": {"rows": 2, "cols": 2, "cw": 8, "ch": 8}}'}
    assert "sprite sheet: 2 rows of 2" in attrs.build_prompt(FakeDB([], {}), sheet)
    assert "keyframes" not in attrs.build_prompt(FakeDB([], {}), ROW)


def test_captioner_prompt_follows_the_layout():
    """qwen3-vl is asked about the change across a GIF, not the grid."""
    from pad import caption
    gif = {"grid": {"rows": 3, "cols": 4, "cells": 11, "cw": 8, "ch": 8}}
    p = caption.prompt_for({**gif, "alpha_ratio": None})
    assert p.startswith("This image is an animated GIF shown as 11 keyframes")
    assert "Do not count the frames" in p
    assert caption.prompt_for({"grid": None, "alpha_ratio": 0}) == caption.PROMPT


def test_transparent_background_is_stated():
    """Both instructable models hear that a mostly clear canvas has no background."""
    from pad import caption
    clear = {**ROW, "alpha_ratio": 0.6, "grid": None}
    assert caption.prompt_for(clear).startswith(caption.TRANSPARENT)
    assert "background is transparent" in attrs.build_prompt(FakeDB([], {}), clear)
    assert "transparent" not in attrs.build_prompt(FakeDB([], {}), ROW)


def test_the_vlm_sees_black_under_alpha_and_embed_keeps_its_input():
    """`bg` composites the junk under alpha=0 away; the default is still
    convert("RGB"), which every stored `emb_image` vector was written from."""
    import numpy as np
    from PIL import Image
    from pad import caption
    a = np.zeros((8, 8, 4), np.uint8)
    a[..., :3] = (200, 30, 90)          # junk RGB under a fully clear canvas
    a[2:6, 2:6] = (10, 220, 10, 255)
    im = Image.fromarray(a, "RGBA")
    assert np.asarray(caption.prepare(im, bg=True))[0, 0].tolist() == [0, 0, 0]
    assert np.asarray(caption.prepare(im))[0, 0].tolist() == [200, 30, 90]


def test_the_vlm_cap_averages_and_leaves_small_images_alone():
    """Over LLM_MAX_PX the shrink is the model's own bicubic, not a NEAREST
    that drops rows; at or under it the image is not touched."""
    import numpy as np
    from PIL import Image
    from pad import caption
    stripes = np.zeros((1000, 1000, 3), np.uint8)
    stripes[:, ::2] = 255               # 1px columns: NEAREST keeps only some
    out = caption.cap(Image.fromarray(stripes))
    assert max(out.size) == caption.LLM_MAX_PX
    assert len(np.unique(np.asarray(out))) > 2      # averaged, not picked
    small = Image.new("RGB", (300, 200))
    assert caption.cap(small) is small


def test_captioner_is_told_the_heads_medium():
    """A row the kind head calls a 3D render is not told it is pixel art (§ 14ex)."""
    from pad import caption
    row = {"grid": None, "alpha_ratio": 0}
    assert caption.prompt_for({**row, "kind": "pixel art"}) == caption.PROMPT
    p = caption.prompt_for({**row, "kind": "3d render"})
    assert p.startswith("A 3D render, shown enlarged. First name")
    assert "Pixel art" not in p


def test_a_failed_qwen_request_is_data_for_the_stage_and_an_error_for_a_probe(monkeypatch):
    """`run` leaves a failed row pending and counts it; a probe must not read
    an outage as empty captions."""
    import pytest
    from PIL import Image
    from pad import caption

    def down(*a, **k):
        raise OSError("429")
    monkeypatch.setattr(caption, "ask", down)
    im = Image.new("RGB", (8, 8))
    assert list(caption.llamaswap([im], soft=True)) == [None]
    with pytest.raises(OSError):
        list(caption.llamaswap([im]))

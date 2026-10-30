import numpy as np

from probes import vlm_draw as v


def test_apply_palette_rows_pixels():
    grid = np.zeros((v.SIZE, v.SIZE), int)
    pal = ["#000000", "#ffffff"]
    v.apply(grid, pal, {"palette": [{"i": 2, "hex": "#ff0000"}], "rows": [{"y": 1, "row": "2" * v.SIZE}],
                        "pixels": [{"x": 3, "y": 0, "c": 1}, {"x": 5, "y": 0, "c": 15}]})
    assert pal == ["#000000", "#ffffff", "#ff0000"]
    assert (grid[1] == 2).all() and grid[0, 3] == 1 and grid[0, 4] == 0
    assert grid[0, 5] == 2  # an index past the palette is clamped to its last entry
    assert v.render(grid, pal)[0, 3].tolist() == [255, 255, 255]


def test_orphans_and_short_rows():
    assert v.parse_row("1z") == [1, 0] + [0] * (v.SIZE - 2)
    grid = np.zeros((v.SIZE, v.SIZE), int)
    grid[10, 10] = 1
    s = v.stats(grid, ["#000000", "#ffffff"])
    assert s["orphan_pixels"] == 1 and s["orphans_at"] == [[10, 10]] and s["colours_used"] == 2


def test_shapes_paint_indices_in_order():
    grid = np.zeros((v.SIZE, v.SIZE), int)
    v.shapes(grid, [{"kind": "rect", "xy": [10, 10, 0, 0], "c": 2}, {"kind": "line", "xy": [0, 5, 20, 5], "c": 3}])
    assert grid[0, 0] == 2 and grid[10, 10] == 2 and grid[5, 3] == 3 and grid[5, 15] == 3 and grid[11, 11] == 0
    assert set(np.unique(grid)) == {0, 2, 3}  # no antialiased in-between indices

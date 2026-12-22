import numpy as np

from pad import objects


def test_bridge_parts_neighbours_but_keeps_what_is_held():
    fg = np.zeros((20, 40), bool)
    fg[2:18, 2:12] = True     # a figure
    fg[2:18, 13:23] = True    # its neighbour, a pixel away
    fg[8:10, 24:26] = True    # what it holds, a pixel off its hand
    lab = objects.pieces(fg)
    assert lab.max() == 2
    assert lab[9, 24] == lab[9, 20] != lab[9, 5]
    # a model's mask is not trusted that far: GAP merges all three
    assert objects.pieces(fg, bridge=None).max() == 1


def test_montage_cells_part_opaque_frames():
    # two 8x8 GIF frames side by side, each an opaque backdrop with a sprite
    a = np.zeros((8, 16, 4), np.uint8)
    a[..., :3], a[..., 3] = 200, 255
    a[2:6, 5:8, :3] = 30
    a[2:6, 8:11, :3] = 30          # touches the next frame's sprite
    lab = objects.islands(a, a[..., 3] > 0, True, grid={"rows": 1, "cols": 2, "cw": 8, "ch": 8, "cells": 2})
    assert lab.max() == 2
    assert (lab > 0).sum() == 24


def test_same_ignores_numbering():
    a = np.array([[0, 1, 1, 2]])
    assert objects.same(a, np.array([[0, 2, 2, 1]]))
    assert not objects.same(a, np.array([[0, 1, 1, 1]]))
    assert not objects.same(a, np.array([[1, 1, 1, 2]]))


def test_cut_keeps_a_seam_and_glues_a_noise_gap():
    inst = np.zeros((20, 30), np.int32)
    inst[3:17, 2:14], inst[3:17, 14:26] = 1, 2      # two figures touching
    fg = inst > 0
    seam = objects.seams(inst)
    assert seam[5, 13] and seam[5, 14] and not seam[5, 5]
    lab = objects.cut(fg, seam)
    assert lab.max() == 2 and (lab > 0).sum() == fg.sum()
    assert lab[5, 3] != lab[5, 25]
    # a 1px crack the mask has and the drawing does not: glued, no seam there
    fg[10, 2:14] = False
    assert objects.cut(fg, np.zeros_like(fg)).max() == 1


def test_near_seams_reach_across_the_glue():
    inst = np.zeros((20, 30), np.int32)
    inst[3:17, 2:13], inst[3:17, 16:27] = 1, 2      # 3 px apart: GAP glues them
    fg = inst > 0
    assert not objects.seams(inst).any()
    assert objects.cut(fg, objects.seams(inst)).max() == 1
    lab = objects.cut(fg, objects.seams(inst, 5))
    assert lab.max() == 2 and lab[5, 3] != lab[5, 25]


def test_match_forgives_edges_not_merges():
    a = np.zeros((10, 20), np.int32)
    a[2:8, 2:9], a[2:8, 11:18] = 1, 2
    b = a.copy()
    b[2, 2:9] = 0                                  # an edge moved
    assert objects.match(a, b)
    assert not objects.match(a, (a > 0).astype(np.int32))


def test_compose_labels_every_sprite_exactly():
    rng = np.random.default_rng(0)
    s = np.zeros((8, 6, 4), np.uint8)
    s[1:7, 1:5] = 255     # white; seed 0 draws no white backdrop
    for _ in range(20):
        im, inst = objects.compose([s, s, s], rng, panel=0.5, sheet=0.5)
        assert np.asarray(im).shape[:2] == inst.shape
        assert 1 <= inst.max() <= 3     # a pile may bury one under the others
        # every labelled pixel is sprite and every sprite pixel is labelled
        white = (np.asarray(im) == 255).all(-1)
        assert white[inst > 0].all()
        # ...and only a sprite buried to under SPECK px goes unlabelled, as dust
        assert (white & (inst == 0)).sum() < 3 * objects.SPECK


def test_compose_near_keeps_labels_and_the_held_stream():
    s = np.zeros((8, 6, 4), np.uint8)
    s[1:7, 1:5] = (40, 30, 50, 255)
    plain = [objects.compose([s, s], np.random.default_rng(k)) for k in range(20)]
    again = [objects.compose([s, s], np.random.default_rng(k), near=0.0) for k in range(20)]
    assert all((np.asarray(a[0]) == np.asarray(b[0])).all() for a, b in zip(plain, again))
    close = 0
    for k in range(20):
        im, inst = objects.compose([s], np.random.default_rng(k), near=1.0)
        assert int((inst > 0).sum()) == 24      # the label is the alpha, whatever the ground
        close += np.abs(np.asarray(im)[0, 0].astype(int) - (40, 30, 50)).max() <= 32
    assert close >= 14      # a quarter are checkers, whose corner may be the other colour


def test_compose_hard_keeps_image_and_label_aligned():
    s = np.zeros((12, 10, 4), np.uint8)
    s[1:11, 1:9] = (200, 40, 40, 255)
    for k in range(60):
        rng = np.random.default_rng(k)
        im, inst = objects.compose([s] * 6, rng, panel=0.3, sheet=0.3, hard=set(objects.HARD) if k % 2 else True)
        assert np.asarray(im).shape[:2] == inst.shape and inst.max() <= 6
    # no labelled pixel is ever backdrop or clutter (a grown outline is the sprite, in its own colour)
    for k in range(40):
        im, inst = objects.compose([s] * 6, np.random.default_rng(k), hard=set(objects.HARD) - {"lossy", "repeat", "near", "outline", "drop"})
        red = (np.asarray(im) == (200, 40, 40)).all(-1)
        assert red[inst > 0].all()
        # a gap in the ground's colour keeps the label, but never over most of an object
        im, inst = objects.compose([s] * 6, np.random.default_rng(k), hard={"drop"})
        red = (np.asarray(im) == (200, 40, 40)).all(-1)
        assert all(red[inst == j].mean() >= 0.5 for j in range(1, inst.max() + 1))


def test_compose_cols_lays_strips_at_one_scale():
    rng = np.random.default_rng(0)
    s = np.zeros((8, 6, 4), np.uint8)
    s[1:7, 1:5] = 255
    for cols, n in ((1, 12), (12, 12), (4, 12)):
        _, inst = objects.compose([s] * n, rng, cols=cols)
        assert inst.max() == n          # one scale: every sprite the same 6x4 piece
        assert {int((inst == k).sum()) for k in range(1, n + 1)} == {24}
        rows = -(-n // cols)
        assert (inst.shape[0] > inst.shape[1]) == (rows > cols)


def test_store_one_writes_the_pieces(tmp_path, monkeypatch):
    from PIL import Image
    a = np.zeros((10, 20, 4), np.uint8)
    a[2:8, 2:8] = a[2:8, 12:18] = 255
    Image.fromarray(a).save(tmp_path / "x.png")
    monkeypatch.setattr(objects, "_dir", lambda: tmp_path)
    i, v = objects._store_one((12345, str(tmp_path / "x.png"), False, None))
    assert v["n"] == 2
    assert np.asarray(Image.open(objects.piece_path(12345))).max() == 2
    assert objects._store_one((1, str(tmp_path / "missing.png"), False, None)) == (1, None)


def test_join_maps_card_taps_to_pieces(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(objects, "_dir", lambda: tmp_path)
    lab = np.zeros((24, 24), np.uint16)
    lab[2:8, 2:8], lab[2:8, 14:20], lab[16:22, 2:8] = 1, 2, 3
    Image.fromarray(lab).save(tmp_path / "7.png")
    k, sep = 16, 1                      # card_png's scale and separator at 24 px
    over = lambda x, y: ((24 + sep + x) * k + 3, y * k + 3)     # a tap on the overlay half
    assert not objects.join(7, None, [over(10, 10), over(4, 4)])    # backdrop and one piece
    assert objects.join(7, None, [(4 * k, 4 * k), over(16, 4)])     # left half and right half
    fixed = np.asarray(Image.open(tmp_path / "fixed" / "7.png"))
    assert fixed[4, 4] == fixed[4, 16] != fixed[18, 4] and fixed.max() == 2
    assert objects.join(7, None, []) and not (tmp_path / "fixed" / "7.png").exists()


def test_join_card_gestures(tmp_path, monkeypatch):
    monkeypatch.setattr(objects, "_dir", lambda: tmp_path)
    top = np.zeros((24, 24), np.int32)
    top[2:8, 2:8], top[2:8, 14:20], top[16:22, 2:20] = 1, 2, 3      # 3 holds two things
    fine = np.zeros_like(top)
    fine[16:22, 2:8], fine[16:22, 12:20] = 1, 2
    objects.save_join(7, top, fine)
    tap = lambda x, y: (x * 16 + 3, y * 16 + 3)         # card_png's scale at 24 px
    assert not objects.edit(7, "join", [tap(4, 4), tap(10, 10)])    # a piece and backdrop
    assert objects.edit(7, "open", [tap(4, 18)]) and not objects.edit(7, "open", [tap(4, 4)])
    st = objects.join_state(7)
    assert len({st["obj"][18, 4], st["obj"][18, 10], st["obj"][18, 16]}) == 3
    assert objects.edit(7, "join", [tap(4, 18), tap(10, 18)])       # the sliver between is the left thing's
    assert objects.edit(7, "group", [tap(4, 4), tap(16, 4)]) and not objects.edit(7, "group", [tap(4, 4), tap(16, 4)])
    assert objects.edit(7, "bad", [tap(16, 18)])
    st = objects.join_state(7)
    assert st["piece"][18, 4] == st["piece"][18, 10] != st["piece"][18, 16]
    assert st["obj"][4, 4] == st["obj"][4, 16] and st["piece"][4, 4] != st["piece"][4, 16]
    assert st["bad"][18, 16] and not st["bad"][18, 4]
    rgba, top, fine = objects.join_card(7, np.full((24, 24, 4), 255, np.uint8), [1])
    assert top[18, 16] == 0 and rgba[18, 16, 3] == 0 and rgba[18, 4, 3] == 255      # the bad piece is not a label
    assert top[18, 4] == fine[18, 4] and top[4, 4] == top[4, 16] and len({fine[4, 4], fine[4, 16], top[4, 4]}) == 3
    assert objects.edit(7, "drop", []) and objects.join_state(7)["obj"].max() == 3
    # cut: the tapped colour leaves its piece as a part of the same object
    from PIL import Image
    img = np.full((24, 24, 4), 255, np.uint8)
    img[2:5, 2:8, :3] = 0
    Image.fromarray(img).save(tmp_path / "a.png")
    assert objects.edit(7, "cut", [tap(4, 3)], path=tmp_path / "a.png")
    assert not objects.edit(7, "cut", [tap(16, 4)], path=tmp_path / "a.png")      # one colour: nothing to cut
    st = objects.join_state(7)
    assert st["obj"][3, 4] == st["obj"][6, 4] and st["piece"][3, 4] != st["piece"][6, 4]
    # line: a stroke from backdrop to backdrop severs the piece it crosses; one that stops inside does not
    assert not objects.edit(7, "line", [tap(15, 5), tap(17, 5)])
    assert objects.edit(7, "line", [tap(12, 5), tap(21, 5)])
    st = objects.join_state(7)
    assert st["obj"][3, 16] == st["obj"][7, 16] and st["piece"][3, 16] != st["piece"][7, 16]
    assert (st["piece"][2:8, 14:20] > 0).all() and len(np.unique(st["piece"][2:8, 14:20])) == 2


def test_join_cards_are_crops_no_object_is_cut_by(tmp_path, monkeypatch):
    monkeypatch.setattr(objects, "_dir", lambda: tmp_path)
    top = np.zeros((40, 400), np.int32)
    for k in range(20):                                 # a strip of 20 sprites: two cards of ten
        top[10:30, k * 20 + 2:k * 20 + 18] = k + 1
    vals = objects.save_join(7, top, top.copy())
    st = objects.join_state(7)
    assert [v["n"] for v in vals] == [10, 10] and len(st["boxes"]) == 2
    assert all(len(np.unique(st["card"][top == k + 1])) == 1 for k in range(20))
    y0, y1, x0, x1 = st["boxes"][1]
    k = 384 // max(y1 - y0, x1 - x0)
    tap = lambda x, y: ((x - x0) * k, (y - y0) * k)     # a tap is in the crop's pixels
    assert objects.edit(7, "join", [tap(210, 20), tap(230, 20)], 2)
    st = objects.join_state(7)
    assert st["piece"][20, 210] == st["piece"][20, 230] != st["piece"][20, 250]
    rgba, lab, _ = objects.join_card(7, np.full((40, 400, 4), 255, np.uint8), ["2"])
    assert lab[20, 210] and not lab[20, 10] and rgba[20, 10, 3] == 0 and rgba[5, 10, 3] == 255    # crop 1 was not graded
    assert objects.edit(7, "drop", [], 2) and objects.join_state(7)["piece"][20, 210] != objects.join_state(7)["piece"][20, 230]
    # one object wider than a card, with more under it than a card holds, is cut by its finer pieces
    big = np.ones((40, 400), np.int32)
    assert len(objects.save_join(8, big, top)) > 1 and objects.join_state(8)["card"].min() == 1


def test_stitch_rebuilds_a_long_cut_from_its_windows():
    gold = np.zeros((10, 41), np.int32)
    gold[2:5, 2:5] = 1          # inside the first window
    gold[6:9, 3:38] = 2         # a bar across every window
    gold[1:4, 22:25] = 3        # in the overlap of two windows
    gold[2:6, 36:40] = 4        # against the far end
    ws = objects.windows(gold.shape)
    assert len(ws) > 2 and objects.windows((10, 14)) == [(slice(0, 10), slice(0, 14))]
    cuts = [(ys, xs, np.unique(gold[ys, xs], return_inverse=True)[1].reshape(10, 10)) for ys, xs in ws]
    assert objects.same(objects.stitch(gold.shape, cuts), gold)


def test_pair_png_zooms_to_the_two_pieces(tmp_path, monkeypatch):
    import io
    from PIL import Image
    monkeypatch.setattr(objects, "_dir", lambda: tmp_path)
    a = np.zeros((40, 200, 4), np.uint8)
    a[4:12, 4:12] = a[4:12, 14:20] = a[20:30, 150:190] = (200, 40, 40, 255)
    Image.fromarray(a).save(tmp_path / "x.png")
    lab = np.zeros((40, 200), np.uint8)
    lab[4:12, 4:12], lab[4:12, 14:20] = 1, 2
    (tmp_path / "pairs").mkdir()
    Image.fromarray(lab).save(objects.pair_path(7, "join-0"))
    im = Image.open(io.BytesIO(objects.pair_png(7, str(tmp_path / "x.png"), "join-0")))
    # a 16 px pair on a 200 px sheet fills the card: the far sprite is cropped away
    assert im.width > 2 * 16 * 8 and im.height >= 8 * 8
    px = np.asarray(im.convert("RGB"))
    assert px[:, px.shape[1] // 2:, 2].max() > 200       # B is blue on the overlay half
    assert objects.pair_png(7, str(tmp_path / "x.png"), "join-9") is None


def test_compose_repeat_never_buries_a_copy():
    s = np.zeros((12, 10, 4), np.uint8)
    s[1:11, 1:9] = (200, 40, 40, 255)
    t = s.copy()
    t[..., :3] = 90
    for k in range(40):
        _, inst = objects.compose([s, t, s, t, s], np.random.default_rng(k), hard={"repeat", "crowd"})
        size = np.bincount(inst.ravel())[1:].tolist()
        assert len(size) == 5 and set(size) <= {80, 320}      # whole, at 1x or 2x


def test_pair_levels_parts_stay_under_the_join_and_separate_leaves(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(objects, "_dir", lambda: tmp_path)
    (tmp_path / "pairs").mkdir()
    lab = np.zeros((10, 40), np.int32)
    lab[2:8, 2:30], lab[2:8, 32:38] = 1, 2        # a join of four pieces, and a bystander
    for k, x in enumerate((2, 8, 14, 20)):
        pm = np.zeros(lab.shape, np.uint8)
        pm[2:8, x:x + 4], pm[2:8, 24:30] = 1, 2
        Image.fromarray(pm).save(objects.pair_path(7, f"join-{k}"))
    top, fine = objects.pair_levels(7, lab, [("join-0", "a_of_b"), ("join-1", "same"), ("join-2", "mask"),
                                             ("join-3", "separate"), ("join-9", "parts")])
    assert top[4, 3] == top[4, 9] == top[4, 15] == top[4, 25] == 1 and top[4, 21] not in (0, 1, 2)
    assert fine[4, 3] not in (0, 1) and fine[4, 9] == fine[4, 25] == 1 and fine[4, 15] == 0
    assert fine[4, 21] == top[4, 21] and (top[:, 32:] == lab[:, 32:]).all() and (fine[:, 32:] == lab[:, 32:]).all()


def test_sprites_peels_each_cell_and_keeps_a_ground_coloured_outline():
    a = np.zeros((24, 48, 4), np.uint8)
    a[..., 3] = 255
    a[:, :24, :3], a[:, 24:, :3] = (0, 200, 200), (200, 0, 200)     # two cells, a fill each
    a[6:18, 6:18, :3] = a[6:18, 30:42, :3] = (20, 20, 20)           # outlined, a face inside
    a[7:17, 7:17, :3] = a[7:17, 31:41, :3] = (200, 30, 30)
    a[9:11, 9:15, :3] = a[9:11, 33:39, :3] = (250, 250, 250)
    for x in (6, 30):                               # not a rectangle: that is a cell, and is peeled
        a[6:10, x:x + 4, :3] = a[14:18, x + 8:x + 12, :3] = a[0, x - 6, :3]
    p = objects.sprites(a, np.ones((24, 48), bool))
    assert p.max() == 2 and {int((p == j).sum()) for j in (1, 2)} == {112} and p[12, 12] != p[12, 36]
    # a figure on black whose inner lines are black too stays one piece
    b = np.zeros((40, 40, 4), np.uint8)
    b[..., 3] = 255
    b[8:32, 8:32, :3] = (220, 160, 120)
    b[8:32, 20, :3] = 0
    b[8:14, 8:14, :3] = b[26:32, 26:32, :3] = 0     # not a rectangle either
    m = np.ones((40, 40), bool)
    m[:20, :6] = False                              # a blob, not a box
    assert objects.sprites(b, m).max() == 1


def test_parted_tells_a_split_from_a_merge():
    gold = np.zeros((10, 30), np.int32)
    gold[2:8, 2:12], gold[2:8, 16:26] = 1, 2
    cut = gold.copy()
    cut[2:8, 7:12] = 3                             # the first object cut in half
    assert (objects.parted(cut, gold), objects.parted(gold, cut)) == (1, 0)
    assert (objects.parted((gold > 0).astype(np.int32), gold), objects.parted(gold, (gold > 0).astype(np.int32))) == (0, 1)


def test_solid_keeps_blobs_and_drops_the_rim():
    top = np.zeros((24, 24), np.int32)
    top[2:22, 2:22] = 1
    fine = np.where(top > 0, 1, 0)
    fine[3:21, 3:12], fine[3:21, 12:21] = 2, 3      # two halves inside a 1 px rim
    out = objects.solid(top, fine)
    assert len(np.unique(out[top > 0])) == 2 and (out[top == 0] == 0).all()
    fine[3:21, 3:21] = 2                            # one part and its rim: nothing to open
    assert len(np.unique(objects.solid(top, fine)[top > 0])) == 1


def test_tap_makes_a_part_inside_its_object(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(objects, "_dir", lambda: tmp_path)
    top = np.zeros((24, 24), np.int32)
    top[2:22, 2:12], top[2:22, 14:22] = 1, 2
    objects.save_join(7, top, top.copy(), n=1, side=1 << 30)
    Image.fromarray(np.full((24, 24, 4), 255, np.uint8)).save(tmp_path / "a.png")
    st = objects.join_state(7)
    assert len(st["boxes"]) == 2                        # one object a card
    y0, y1, x0, x1 = st["boxes"][0]
    k = 384 // max(y1 - y0, x1 - x0)
    tap = lambda x, y: ((x - x0) * k, (y - y0) * k)

    # SAM's three masks: one spilling into the neighbour, a tighter one, the whole crop
    def masks(id_, key, a, pts):
        ms = [np.zeros(a.shape[:2], bool) for _ in range(3)]
        ms[0][4 - y0:10 - y0, :], ms[1][4 - y0:8 - y0, 4 - x0:8 - x0], ms[2][:] = True, True, True
        return ms
    monkeypatch.setattr(objects, "tap_masks", masks)
    assert objects.edit(7, "tap", [tap(5, 5), tap(6, 6), tap(7, 5)], 1, tmp_path / "a.png")
    st = objects.join_state(7)
    part = st["piece"] == st["piece"][5, 5]
    assert part.sum() == 60 and (st["obj"][part] == 1).all()       # clipped to its object: the parent contains it
    assert (st["obj"] == top).all() and st["piece"][5, 16] == 2
    # the taps are stored with the part they made: crop, label, SAM's mask, row, column
    assert st["taps"].tolist() == [[1, 3, 0, 5, 5], [1, 3, 0, 6, 6], [1, 3, 0, 5, 7]]
    # alt takes the first mask back and makes the next the part; the whole object is never one
    assert objects.edit(7, "tap", [tap(5, 5), tap(6, 6), tap(7, 5)], 1, tmp_path / "a.png", alt=1)
    st = objects.join_state(7)
    assert (st["piece"] == st["piece"][5, 5]).sum() == 16 and st["piece"][9, 5] == 1
    assert st["taps"][:, 2].tolist() == [1, 1, 1] and len(st["taps"]) == 3      # the taken-back part's taps went with it
    assert objects.edit(7, "bad", [tap(5, 15)], 1) and len(objects.join_state(7)["taps"]) == 3     # another gesture keeps them
    assert objects.edit(7, "tap", [tap(5, 5)], 1, tmp_path / "a.png", alt=2) and (objects.join_state(7)["piece"] > 2).sum() == 60
    assert objects.card_png(7, tmp_path / "a.png", objects.J, 1)
    assert objects.edit(7, "drop", [], 1) and not len(objects.join_state(7)["taps"])

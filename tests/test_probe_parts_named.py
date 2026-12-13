import numpy as np
from PIL import Image

from probes import parts_named as pn


def test_a_noun_every_caption_uses_does_not_name_the_part():
    base = {"hair": 0.5, "sword": 0.01, "moon": 0.001}
    got = pn.z_rank({"hair": 18, "sword": 6, "moon": 1}, 32, base)
    assert got == ["sword", "hair"], "moon: one neighbour's rare noun names nothing"


def test_a_whole_sprite_recolour_and_a_backdrop_swap_are_not_parts(tmp_path):
    art = np.zeros((20, 20), np.uint8)          # 0 backdrop
    art[2:18, 2:18] = 1                          # body, 52% with the head out: the sprite
    art[3:9, 6:14] = 2                           # head, 48 px = 12%
    pal = np.array([[0, 0, 0, 255], [200, 0, 0, 255], [0, 200, 0, 255]], np.uint8)

    def save(name, **swap):
        p, q = tmp_path / f"{name}.png", pal.copy()
        for k, v in swap.items():
            q[int(k[1:])] = v
        Image.fromarray(q[art], "RGBA").save(p)
        return str(p)

    fam = [save("rep"), save("head", c2=[9, 9, 9, 255]), save("body", c1=[8, 8, 8, 255]),
           save("back", c0=[7, 7, 7, 255])]
    (part,) = pn.eligible(fam[0], fam)
    assert part["box"] == (6, 3, 14, 9) and part["share"] == 0.12


def test_the_read_pairs_arms_on_the_cards_both_answered():
    cards = [{"id": i, "top": {"neighbours": ["a"], "zeroshot": ["b"], "prior": []}}
             for i in range(4)]
    verdict = {(i, "a"): True for i in range(4)} | {(i, "b"): i < 1 for i in range(3)}
    rates, diffs = pn.read(cards, verdict)
    assert rates == [("neighbours", 4, 4), ("zeroshot", 1, 3), ("prior", 0, 0)]
    assert round(diffs["zeroshot"][0], 3) == 0.667 and diffs["zeroshot"][3] == 3
    assert "prior" not in diffs

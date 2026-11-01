from probes.pixeldit_draw import AREA_HI, AREA_LO, size


def test_size_is_an_integer_multiple_near_the_area_on_the_patch_grid():
    assert size(128, 128, AREA_HI) == (8, 1024, 1024)
    assert size(128, 128, AREA_LO) == (4, 512, 512)
    assert size(100, 60, AREA_HI) == (13, 1312, 784)  # 13.2 -> 13; 1300 rounds up to the grid
    assert size(200, 120, AREA_HI) == (6, 1200, 720)  # 6.6 is nearer 7, but 7 is 1.12 Mpx: past the 1.1x cap
    assert size(600, 600, AREA_HI) == (1, 608, 608)  # 2 would be 1.37 Mpx
    assert size(32, 256, AREA_HI) == (6, 192, 1536)  # the long side caps a strip below its area's 11
    assert size(512, 512, AREA_LO) == (1, 512, 512)  # never shrunk

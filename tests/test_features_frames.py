"""`n_frames` comes from the container, not from frame 0.

`frames` was a stage with a pending set of its own; it is one getattr inside
`features.extract` now (redesign § 8) - +0.49ms on a GIF and nothing measurable
on PNG or WebP - so this is a test of that function rather than of a runner,
and there is no pending set left to be resumable about.
"""
from PIL import Image

from pad import features


def test_counts_the_container_not_frame_zero(tmp_path):
    still = tmp_path / "s.png"
    Image.new("RGB", (8, 8), "red").save(still)
    anim = tmp_path / "a.gif"
    # the frames have to differ in *colour*: Pillow drops a GIF frame whose
    # pixels are identical to the last, and "P" images share the default palette
    shades = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(5)]
    shades[0].save(anim, save_all=True, append_images=shades[1:])

    assert features.extract(str(still))["n_frames"] == 1
    assert features.extract(str(anim))["n_frames"] == 5

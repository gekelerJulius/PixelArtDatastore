"""The `frames` stage: images.n_frames from the container, not from frame 0."""
from PIL import Image

from pad import groups
from pad.db import connect


def _store(tmp_path):
    db = connect(":memory:")
    still = tmp_path / "s.png"
    Image.new("RGB", (8, 8), "red").save(still)
    anim = tmp_path / "a.gif"
    # the frames have to differ in *colour*: Pillow drops a GIF frame whose
    # pixels are identical to the last, and "P" images share the default palette
    shades = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(5)]
    shades[0].save(anim, save_all=True, append_images=shades[1:])
    for i, p in enumerate((still, anim), 1):
        db.execute("INSERT INTO images (id, path, sha256, added_at, width, height,"
                   " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
                   " bytes, phash, dhash) VALUES (?,?,'x',0,8,8,1,1,'[]',0,0,'PNG',0,0,0)",
                   (i, str(p)))
    db.commit()
    return db


def test_counts_the_container_not_frame_zero(tmp_path):
    db = _store(tmp_path)
    assert dict(groups.count_frames(db)) == {1: 1, 2: 5}
    assert db.execute("SELECT count(*) FROM (" + groups.FRAMES_PENDING + ")"
                      ).fetchone()[0] == 0
    # resumable and idempotent: nothing pending, nothing re-read
    assert list(groups.count_frames(db)) == []


def test_unreadable_leaves_the_pending_set(tmp_path):
    db = _store(tmp_path)
    (tmp_path / "a.gif").write_bytes(b"not a gif")
    assert dict(groups.count_frames(db))[2] == 1     # 1, never NULL: a row that
    assert db.execute("SELECT count(*) FROM (" + groups.FRAMES_PENDING + ")"
                      ).fetchone()[0] == 0          # cannot be read is not pending

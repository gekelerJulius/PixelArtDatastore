"""The scoring pass: does it read the vectors back, score them and store them."""
import numpy as np

from pad import notpix
from pad.db import connect, vec_table


def test_scores_stores_and_resumes(monkeypatch):
    dim = 1152
    pixel = np.zeros(dim, np.float32); pixel[0] = 1.0     # the "pixel art" direction
    photo = np.zeros(dim, np.float32); photo[1] = 1.0     # the "not pixel art" one
    # one prompt vector per side, so the score is just cos(photo) - cos(pixel)
    monkeypatch.setattr(notpix, "embed", type("E", (), {"query_text": staticmethod(
        lambda s: np.stack([photo if s is notpix.NOT_PIXEL else pixel]))}))

    db = connect(":memory:")
    vec_table(db, "emb_image", dim)
    for i, v in enumerate([pixel, photo, (pixel + photo) / np.sqrt(2)], 1):
        db.execute("INSERT INTO images (id, path, sha256, source, added_at, width,"
                   " height, pixel_scale, n_colors, palette, has_alpha, alpha_ratio,"
                   " format, bytes, phash, dhash) VALUES (?,?,'x','t',0,8,8,1,4,'[]',"
                   "0,0.0,'PNG',1,0,0)", (i, f"/{i}.png"))
        db.execute("INSERT INTO emb_image (image_id, embedding) VALUES (?,?)",
                   (i, v.astype(np.float32).tobytes()))

    assert list(notpix.run(db)) == [(3, 3)]
    got = dict(db.execute("SELECT image_id, notpix FROM stats"))
    assert got[1] < 0 < got[2], got               # sprite negative, photo positive
    assert abs(got[3]) < 1e-6, got                # dead centre scores zero
    # scored rows are not rescored, so the pass is resumable
    assert list(notpix.run(db)) == []
    assert list(notpix.run(db, redo=True)) == [(3, 3)]
    print("ok: notpix scores, stores, and skips what it already scored")


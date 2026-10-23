"""Restoration tests.

restore() only ever reads the image file. PixelGPT's manifest is used purely as
a yardstick here — it is never an input — so the blind section below exercises
exactly the same code path that runs on a scraped JPEG with no metadata.
"""
from _store import add, scratch, vec_table
import os

import numpy as np
from PIL import Image, ImageFilter

from pad import clean


def regions(a):
    """Map each pixel to a colour id. Two images with the same region map are
    the same artwork, whatever the exact RGB values drifted to."""
    flat = a.reshape(-1, a.shape[-1])
    _, inv = np.unique(flat, axis=0, return_inverse=True)
    return inv.reshape(a.shape[:2])


def jpeg(tmp, src, scale, quality, name):
    im = Image.open(src).convert("RGB")
    p = f"{tmp}/{name}.jpg"
    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(p, quality=quality)
    return p, np.asarray(im)


def test_against_known_palettes(rows, tmp):
    """Ground truth: does the recovered palette match the one it was drawn with?"""
    for quality, need in ((95, 1.0), (80, 0.85)):
        exact = 0
        for i, row in enumerate(rows):
            truth = int(row["meta"]["max_colors"])
            path, orig = jpeg(tmp, row["path"], 8, quality, f"t{i}_q{quality}")
            img, info = clean.restore(path)
            got = np.asarray(img.convert("RGB"))
            assert info["scale"] == 8 and got.shape == orig.shape, info
            exact += info["true_colors"] == truth and np.array_equal(
                regions(got), regions(orig))
        assert exact >= need * len(rows), f"q{quality}: only {exact}/{len(rows)}"
        print(f"  q{quality}: {exact}/{len(rows)} exact palette and structure")


def test_blind(rows, tmp):
    """Invariants that hold with no ground truth available at all."""
    path, _ = jpeg(tmp, rows[0]["path"], 8, 75, "blind")
    img, info = clean.restore(path)
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)

    # cleaning must reduce colours and must not visibly alter the image
    assert info["true_colors"] < len(np.unique(a.reshape(-1, 3), axis=0))
    up = img.convert("RGB").resize((a.shape[1], a.shape[0]), Image.NEAREST)
    assert np.abs(np.asarray(up).astype(int) - a).mean() < 8, "cleaned image drifted"

    # idempotent: re-cleaning a cleaned image changes nothing
    img.save(f"{tmp}/again.png")
    again, info2 = clean.restore(f"{tmp}/again.png")
    assert np.array_equal(np.asarray(again), np.asarray(img)), "not idempotent"
    assert info2["scale"] == 1 and info2["was_lossy"] == 0

    # a lossless PNG keeps every colour; a noisy photo is not flattened into art
    _, info3 = clean.restore(rows[0]["path"])
    assert info3["was_lossy"] == 0
    noise = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    Image.fromarray(noise).save(f"{tmp}/noise.png")
    ninfo = clean.restore(f"{tmp}/noise.png")[1]
    assert ninfo["scale"] == 1 and ninfo["true_colors"] > 1000, ninfo

    # severity drives the merge width, monotonically
    mds = [clean.restore(jpeg(tmp, rows[0]["path"], 8, q, f"m{q}")[0])[1]["merge_dist"]
           for q in (95, 80, 65, 50)]
    assert mds == sorted(mds) and mds[0] < mds[-1], mds
    print(f"  blind invariants hold; merge_dist tracks severity {mds}")


def test_lossless_untouched(db):
    """A lossless file must never be "cleaned" into something different.

    Both halves of this caught real bugs: tolerant grid detection applied to a
    PNG invented a 2x grid and the block median then mixed neighbouring colours
    into new ones, inflating a 311-colour sheet to 497.
    """

    rows = db.execute(
        "SELECT path, n_colors, pixel_scale FROM images "
        "WHERE source = 'pxart' AND state = 'live' ORDER BY id LIMIT 20").fetchall()
    for row in rows:
        img, info = clean.restore(row["path"])
        assert info["was_lossy"] == 0
        assert info["true_colors"] <= row["n_colors"], (row["path"], info)
        # on lossless input the grid must match the exact detector exactly
        assert info["scale"] == row["pixel_scale"], (row["path"], info)
    print(f"  {len(rows)} lossless images pass through without invention")


def test_oversize(tmp):
    """An oversized canvas is cleaned downscaled, never decoded into 90 GB.

    The ceiling is lowered for the test rather than writing a 67-megapixel png:
    what matters is that the result is capped, not that the file is refused.
    (This asserted a refusal, and before that on a 5000x5000 image; both are
    now wrong - oversize sheets are kept, at MAX_PIXELS.)
    """
    from pad import features
    big = os.path.join(tmp, "big.png")
    Image.new("RGB", (200, 200), (30, 30, 30)).save(big)
    real, features.MAX_PIXELS = features.MAX_PIXELS, 100 * 100
    try:
        img, info = clean.restore(big)
    finally:
        features.MAX_PIXELS = real
    assert img.width * img.height <= 100 * 100, img.size
    assert info["native_w"] <= 100, info
    print(f"  200x200 cleaned down to {img.size} instead of refused")


def test_pool_run(tmp):
    """run() must write every row through the pool, bad files included."""
    from PIL import Image as I
    d = scratch()
    vec_table(d, "emb_image", 4)
    for i in range(5):
        p = os.path.join(tmp, f"{i}.png")
        I.fromarray((np.arange(64 * 64 * 3) % 7 * 36).astype(np.uint8)
                    .reshape(64, 64, 3)).resize((256, 256), I.NEAREST).save(p)
        add(d, p, id=i + 1)
    bad = os.path.join(tmp, "bad.png")
    open(bad, "w").write("not an image")
    add(d, bad, id=99)
    d.commit()
    out = list(clean.run(d, root=os.path.join(tmp, "derived")))
    assert len(out) == 6, out
    assert sum(e is not None for _, _, e in out) == 1, out
    assert d.execute("SELECT count(*) FROM images WHERE clean_path IS NULL")\
            .fetchone()[0] == 0
    assert d.execute("SELECT clean_path FROM images WHERE id=99").fetchone()[0] == bad
    d.execute("UPDATE images SET pix_sha='x', shape_sha='x'")
    # a re-clean invalidates what was measured off the old pixels, so run()
    # drops the signatures, the stats and the cosines of the pairs it touches.
    # One table now: `dupes` and `dupe_edges` were two (redesign § 4), and an
    # edge is a foreign key, so both sides are rows that exist.
    d.executemany("INSERT INTO dupe_edges (a_id, b_id, origin, cos, at)"
                  " VALUES (?,?,'dhash',0.999,now())", [(1, 2), (5, 99)])
    assert list(clean.run(d, where="id < 5", root=os.path.join(tmp, "derived"),
                          redo=True))
    # ...and signs them again from the new pixels in the same pass (_derive)
    assert d.execute("SELECT count(*) FROM images WHERE id < 5 AND shape_sha = 'x'")\
            .fetchone()[0] == 0, "a redo must drop the signatures it invalidates"
    assert d.execute("SELECT cos FROM dupe_edges WHERE a_id=1").fetchone()[0] is None, \
        "a redo must un-score the pairs whose vector it just dropped"
    assert d.execute("SELECT cos FROM dupe_edges WHERE a_id=5").fetchone()[0] == 0.999
    assert not list(clean.run(d, root=os.path.join(tmp, "derived")))  # resumable
    print(f"  pool run: 5 cleaned + 1 unreadable, {clean.WORKERS} workers")



def test_sprite_on_a_big_canvas(tmp):
    """A small sprite on a large flat canvas keeps its own resolution.

    The regression that prompted this: judging flatness over the whole canvas
    let any k pass as long as 90% of the *blocks* were background, so a 100x150
    sprite whose canvas is 91% one colour was downscaled 10x and the artwork
    came out as three squares. 206,508 rows - 20% of the corpus - had been
    downscaled below their own pixel grid.
    """
    rng = np.random.default_rng(0)
    a = np.zeros((150, 100, 4), np.uint8)
    a[..., 2], a[..., 3] = 200, 255                       # flat blue canvas
    a[70:100, 40:70, :3] = rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
    Image.fromarray(a).save(f"{tmp}/sprite.png")
    img, info = clean.restore(f"{tmp}/sprite.png")
    assert info["scale"] == 1 and img.size == (100, 150), info

    # ...and the same picture genuinely upscaled 5x is still recognised as 5x,
    # canvas and all, so the fix is not just "never downscale".
    up = Image.fromarray(a).resize((500, 750), Image.NEAREST)
    up.save(f"{tmp}/sprite5.png")
    assert clean.restore(f"{tmp}/sprite5.png")[1]["scale"] == 5
    print("  sprite on a 91%-background canvas keeps its grid; a 5x upscale is found")


def test_shifted_upscale_restores_exactly(tmp):
    """A lossless 8x upscale cropped off the corner comes back at its drawn
    size, every pixel its own, the partial border blocks included."""
    rng = np.random.default_rng(2)
    art = rng.integers(0, 256, (20, 30, 4), dtype=np.uint8)
    art[..., 3] = 255
    up = np.kron(art, np.ones((8, 8, 1), np.uint8))[3:, 5:]
    Image.fromarray(up).save(f"{tmp}/shift.png")
    img, info = clean.restore(f"{tmp}/shift.png")
    assert info["scale"] == 8 and img.size == (30, 20), info
    assert (np.asarray(img.convert("RGBA")) == art).all()


def test_shifted_lossy_upscale_is_found(tmp):
    """The same crop through JPEG: the tolerant grid starts at (0, 0) and
    missed it, so the screenshot kept full size and its noise."""
    rng = np.random.default_rng(3)
    pal = rng.integers(0, 256, (6, 3), dtype=np.uint8)
    art = np.full((24, 32, 3), (40, 90, 160), np.uint8)
    art[6:18, 8:24] = pal[rng.integers(0, 6, (12, 16))]
    up = np.kron(art, np.ones((6, 6, 1), np.uint8))[1:, 3:]
    Image.fromarray(up).save(f"{tmp}/shift.jpg", quality=95, subsampling=0)
    img, info = clean.restore(f"{tmp}/shift.jpg")
    assert info["scale"] == 6 and img.size == (32, 24), info


def test_smooth_photo_has_no_grid(tmp):
    """A blurred field passes the flatness test at every k - a block's mean
    deviation is small when nothing in it is sharp - and was restored at 64,
    512 px to 8. It has no edges on any lattice, so it keeps its size."""
    rng = np.random.default_rng(0)
    noise = Image.fromarray((rng.random((512, 512, 3)) * 255).astype(np.uint8))
    noise.filter(ImageFilter.GaussianBlur(8)).save(f"{tmp}/photo.jpg", quality=90)
    _, info = clean.restore(f"{tmp}/photo.jpg")
    assert info["scale"] == 1, info


def test_webp_codec_decides_lossy(tmp):
    """A lossless WebP is not lossy because of its format name."""
    im = Image.fromarray(np.zeros((16, 16, 3), np.uint8))
    for lossless, anim in ((True, False), (False, False), (True, True), (False, True)):
        p = f"{tmp}/x{lossless}{anim}.webp"
        extra = {"save_all": True, "append_images": [im.rotate(90)]} if anim else {}
        im.save(p, lossless=lossless, **extra)
        with Image.open(p) as f:
            assert clean._lossy(f) is not lossless, (lossless, anim)


def test_animation_becomes_a_keyframe_montage(tmp_path):
    """Enough distinct frames -> one montage image plus its grid (entry 66)."""
    import numpy as np
    from PIL import Image
    from pad import clean

    frames = []
    for i in range(6):
        a = np.zeros((8, 8, 4), np.uint8)
        a[..., 3] = 255
        a[i] = [255, 0, 0, 255]          # one row moves: 1/8 of the pixels
        frames.append(Image.fromarray(a))
    p = tmp_path / "anim.gif"
    frames[0].save(p, save_all=True, append_images=frames[1:], loop=0)

    img, info = clean.restore(str(p))
    assert info["grid"]["cells"] == 6 and not info["noop"]
    assert (info["grid"]["rows"], info["grid"]["cols"]) == (2, 3)
    assert img.size == (3 * info["grid"]["cw"], 2 * info["grid"]["ch"])


def test_a_still_animation_stays_a_still(tmp_path):
    """Under MIN_KEY keyframes nothing is built (entry 66)."""
    import numpy as np
    from PIL import Image
    from pad import clean

    a = np.zeros((8, 8, 4), np.uint8)
    a[..., 3] = 255
    f = Image.fromarray(a)
    p = tmp_path / "still.gif"
    f.save(p, save_all=True, append_images=[f] * 5, loop=0)
    assert "grid" not in clean.restore(str(p))[1]


def test_clean_measures_signs_and_judges_the_grid_it_wrote(tmp):
    """The columns `clean` fills from the pixels in hand are the ones the three
    stages it saves would have computed by decoding the file it wrote."""
    import json
    from PIL import Image as I
    from pad import groups, pixels, variants
    d = scratch()
    vec_table(d, "emb_image", 4)
    rng = np.random.default_rng(1)
    base = rng.integers(0, 6, (40, 40, 1)) * np.array([[[40, 20, 10]]])
    for i in range(4):
        p = os.path.join(tmp, f"{i}.png")
        im = I.fromarray(base.astype(np.uint8))
        # one upscaled (a derived file is written), one left alone (noop), one
        # recoloured copy of it (a family), one lossy
        if i == 0:
            im = im.resize((160, 160), I.NEAREST)
        if i == 2:
            im = I.fromarray(255 - np.asarray(im))
        if i == 3:
            p = p[:-3] + "jpg"
            im.resize((160, 160), I.NEAREST).save(p, quality=90)
        else:
            im.save(p)
        add(d, p, id=i + 1)
    d.commit()
    list(clean.run(d, root=os.path.join(tmp, "derived")))
    for r in d.execute("SELECT id, clean_path, pix_sha, shape_sha, sheet,"
                       " measured_at FROM images").fetchall():
        assert r["measured_at"] is not None and r["sheet"] is not None, r
        assert (r["pix_sha"], r["shape_sha"]) == variants.signature(r["clean_path"])[:2]
        got = d.execute(f"SELECT {', '.join(pixels.COLS)} FROM image_stats"
                        " WHERE image_id=?", (r["id"],)).fetchone()
        want = pixels._job((r["id"], r["clean_path"]))[1:-1]
        # one column is JSONB: the job hands back the text psycopg writes and
        # the row hands back the parsed box, so the row is not one flat array.
        for k, c in enumerate(pixels.COLS):
            if c == "bbox":
                assert json.loads(want[k]) == got[k], (r["id"], c, want[k], got[k])
            elif isinstance(want[k], float):
                assert abs(got[k] - want[k]) < 1e-9, (r["id"], c, got[k], want[k])
            else:
                assert got[k] == want[k], (r["id"], c, got[k], want[k])
        a = np.asarray(I.open(r["clean_path"]).convert("RGBA"))
        assert groups.geometry(a) == r["sheet"]
    assert d.execute("SELECT count(*) FROM membership").fetchone()[0] == 2, \
        "the recolour pair must be attached as `sign` would"

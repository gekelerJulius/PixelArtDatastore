"""Grounding scores. Offline: the text tower is stubbed, the geometry is not."""
from _store import scratch, vec_table
import numpy as np
import pytest

from pad import align, db as dbmod, embed


def test_phrase_takes_the_subject_sentence():
    assert align.phrase("florence2", "The image is a pixel art illustration of a"
                        " white hand. The hand points up.") == "a white hand."
    # a captioner that opens without the boilerplate keeps its first sentence
    assert align.phrase("joycaption", "Pixel art. Dominant colours are yellow."
                        ) == "Pixel art."


def test_tagger_keeps_its_whole_list():
    tags = "1girl, solo, sword, armor"
    assert align.phrase("wd-tagger", tags) == tags


# not named `db`: conftest auto-marks anything taking that fixture as `store`
# and skips it without a live corpus. This one is in-memory and offline.
@pytest.fixture
def mem(monkeypatch):
    d = scratch()
    vec_table(d, "emb_image", 4)
    d.execute("INSERT INTO images (id, path, sha256, added_at, width, height,"
              " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
              " bytes, phash, dhash, artist_text) VALUES"
              " (1,'a','x',0,8,8,1,2,'[]',0,0,'png',1,0,0,'a red eye'),"
              " (2,'b','x',0,8,8,1,2,'[]',0,0,'png',1,0,0,NULL)")
    d.executemany("INSERT INTO captions VALUES (?,?,?,0)",
                  [(1, "florence2", "The image is a drawing of a red flower."),
                   (2, "florence2", "A knight.")])
    for i in (1, 2):
        d.execute("INSERT INTO emb_image VALUES (?,?)",
                  (i, np.array([1, 0, 0, 0], np.float32).tobytes()))
    d.commit()
    # every phrase maps to the same unit vector, so cos is a known 1.0
    monkeypatch.setattr(embed, "query_text",
                        lambda ps, model=None: np.tile(
                            np.array([1, 0, 0, 0], np.float32), (len(ps), 1)))
    return d


def test_scores_every_source_and_clears_the_pending_set(mem):
    list(align.run(mem))
    got = {(r[0], r[1]): r[2] for r in mem.execute("SELECT * FROM align")}
    # image 1 has both a caption and artist words; image 2 only the caption
    assert set(got) == {(1, "florence2"), (1, "artist"), (2, "florence2")}
    assert all(v == pytest.approx(1.0) for v in got.values())
    assert not align.pending(mem)


def test_an_image_with_nothing_to_score_never_enters_the_pending_set(mem):
    """A row that can never be scored must not stall every stage below this."""
    # sources() skips `merged` - it is attrs' own output, so scoring it would be
    # scoring the pipeline against itself. Pending is now "some source of this
    # image is unscored", so an image holding nothing but `merged` has no
    # unscored source and never enters the set; it used to get in on "has a
    # caption" and need a `none` row written to get back out again.
    mem.execute("UPDATE captions SET model='merged' WHERE image_id = 2")
    mem.execute("UPDATE images SET artist_text = '' WHERE id = 2")
    mem.commit()
    assert 2 not in [r[0] for r in align.pending(mem)]
    list(align.run(mem))
    assert not align.pending(mem)


def test_a_source_that_arrives_later_is_still_scored(mem):
    """align used to be one-shot: it scored whatever existed the moment it ran.

    wd-tagger was added after it and went unscored on 5,962 images, and
    `artist` - written three stages later by attrs.focus - had 15 rows in the
    whole table.
    """
    list(align.run(mem))
    assert not align.pending(mem)
    mem.execute("INSERT INTO captions VALUES (1,'wd-tagger','goblin, sword',0)")
    mem.execute("UPDATE images SET artist_text='A goblin.' WHERE id = 2")
    mem.commit()
    assert {r[0] for r in align.pending(mem)} == {1, 2}
    list(align.run(mem))
    assert not align.pending(mem)
    assert {tuple(r) for r in mem.execute(
        "SELECT image_id, source FROM align")} >= {(1, "wd-tagger"), (2, "artist")}

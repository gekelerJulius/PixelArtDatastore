"""The palette tag (entry 58): the metric, the tagging pass, the browse filter.

Rows are built here; nothing reads the corpus. The numbers the entry quoted
(3.05% of the gated corpus at tolerance 12) are `probes/palette_match.py`'s,
against real files - this test guards the shipped code's behaviour, not the
measurement.
"""
import json
from _store import NOW, add

from pad import browse_views, palette, palettes

# The Game Boy screen's four greens, and PICO-8 as `pad/palettes.py` stores it.
GB = ["#0f380fff", "#306230ff", "#8bac0fff", "#9bbc0fff"]
P8 = ["#" + h + "ff" for h in palettes.PALETTES["pico-8"]]
# A colour 12 units from a Game Boy green (inside TOL) and one 13 units away
# (outside it): the tolerance is the whole claim, so the boundary is the test.
NEAR, FAR = "#1b380fff", "#1c380fff"


def test_the_metric_is_the_tolerance():
    pal, lab, names = palette.pack()
    assert palette.of_row(4, GB, GB, pal, lab, names) == ("gameboy", 1.0)
    # a colour nudged by 12 units is the same colour; by 13 it is not, and 4
    # of 5 is under the 90% bar
    assert palette.of_row(5, GB + [NEAR], GB + [NEAR], pal, lab, names)[0] == "gameboy"
    assert palette.of_row(5, GB + [FAR], GB + [FAR], pal, lab, names) is None
    # a colour no published palette has: 4 greens plus a purple is 4 of 5
    assert palette.of_row(5, GB + ["#7f00ffff"], GB + ["#7f00ffff"], pal, lab, names) is None


def test_partial_alpha_is_counted_and_never_matched():
    """An anti-aliased edge is in the denominator, so it can sink a match.

    `clean` quantizes alpha to binary on the lossy path, so a partial alpha is
    exactly the damage the tolerance exists for - and an image whose four solid
    colours are the Game Boy screen plus one soft edge does not qualify.
    """
    pal, lab, names = palette.pack()
    assert palette.of_row(5, GB + ["#0f380f80"], GB + ["#0f380f80"], pal, lab, names) is None
    # alpha 0 is not a colour at all: dropped, not counted
    assert palette.of_row(5, GB + ["#00000000"], GB + ["#00000000"], pal, lab, names) == ("gameboy", 1.0)


def test_true_palette_only_when_it_is_complete():
    """`true_palette` is `np.unique`'s output truncated at 32, so past 32 colours
    it is the 32 darkest colours in the file, not the colours the art is made of.
    """
    fat = P8 + ["#" + h + "ff" for h in palettes.PALETTES["zx-spectrum"]]
    assert palette.pick(40, fat[:32], P8) == P8
    assert palette.pick(32, P8, fat) == P8
    assert palette.pick(None, None, P8) == P8


def test_tags_stores_and_resumes(store):
    """The pass writes one `image_facts` row per image, and skips what it tagged."""
    # palette/true_palette are JSONB, so the colour list goes in as JSON text.
    # `clean_path` is in the pending predicate: the pass reads the colour set
    # `clean` wrote, so an uncleaned row is not stamped for good.
    gb = add(store, "/gb.png", clean_path="/gb.png", true_colors=4,
             palette=json.dumps(GB), true_palette=json.dumps(GB), n_colors=4,
             arrival_at=NOW, pix_conf=0.9)
    p8 = add(store, "/p8.png", clean_path="/p8.png", true_colors=16,
             palette=json.dumps(P8), true_palette=json.dumps(P8), n_colors=16,
             arrival_at=NOW, pix_conf=0.9)
    add(store, "/noise.png", clean_path="/noise.png", true_colors=6,
        palette=json.dumps(GB + [FAR, "#7f00ffff"]),
        true_palette=json.dumps(GB + [FAR, "#7f00ffff"]), n_colors=6,
        arrival_at=NOW, pix_conf=0.9)
    # a row the gate excludes is not tagged
    out = add(store, "/out.png", clean_path="/out.png", true_colors=4,
              palette=json.dumps(GB), true_palette=json.dumps(GB), n_colors=4,
              arrival_at=NOW, pix_conf=0.0, human_medium="photo")

    assert list(palette.run(store)) == [(3, 3)]
    got = dict(store.execute("SELECT image_id, value FROM image_facts"
                             " WHERE attr = 'palette' AND source = 'palette'"))
    assert got == {gb: "gameboy", p8: "pico-8"}, got
    assert store.execute("SELECT conf FROM image_facts WHERE image_id = ?",
                         (p8,)).fetchone()[0] == 1.0
    # the pass is resumable, and `--redo` is the way to re-run it
    assert list(palette.run(store)) == []
    assert list(palette.run(store, redo=True)) == [(3, 3)]
    assert store.execute("SELECT count(*) FROM image_facts WHERE attr = 'palette'"
                         " AND image_id = ?", (out,)).fetchone()[0] == 0
    # an uncleaned row is not stamped for good: its colour set is the raw
    # file's, and `clean` rewrites the input the pass reads
    raw = add(store, "/raw.png", true_colors=4, palette=json.dumps(GB),
              true_palette=json.dumps(GB), n_colors=4, arrival_at=NOW, pix_conf=0.9)
    assert list(palette.run(store)) == []
    assert store.execute("SELECT palette_at FROM images WHERE id=?",
                         (raw,)).fetchone()[0] is None
    # `clean` clears the stamp when it rewrites the colour set (clean.py:507)
    store.execute("UPDATE images SET clean_path='/gb.png', palette_at=NULL"
                  " WHERE id=?", (gb,))
    # one row re-pended, so `done` is that row and `total` is the gated pool
    assert list(palette.run(store)) == [(1, 4)]


def test_browse_filter(store):
    """/images?palette=<slug> serves the tagged rows, and the chip names it."""
    gb = add(store, "/gb.png", clean_path="/gb.png", true_colors=4,
             palette=json.dumps(GB), true_palette=json.dumps(GB), n_colors=4,
             arrival_at=NOW, pix_conf=0.9)
    add(store, "/p8.png", clean_path="/p8.png", true_colors=16,
         palette=json.dumps(P8), true_palette=json.dumps(P8), n_colors=16,
         arrival_at=NOW, pix_conf=0.9)
    list(palette.run(store))

    rows, n, _, _ = browse_views.search({"palette": ["gameboy"]})
    assert n == 1 and rows[0]["id"] == gb, (n, rows)
    page = browse_views.index({"palette": ["gameboy"]})
    assert 'name="palette"' in page and "palette: gameboy" in page
    # unfiltered, the grid sees both rows, and the filter is not in the bar
    assert browse_views.search({})[1] == 2
    assert "palette: gameboy" not in browse_views.index({})

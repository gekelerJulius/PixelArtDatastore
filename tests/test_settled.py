"""A group whose answer is settled must leave the deck - and only that group.

The failure mode is not a wrong card, it is a silent one: a settled attribute
is never asked, so a row that still counts it as outstanding never enters
`JUDGED` and the cached 400 hand back the same twelve images (`label_save`'s
fourth door). The offline half fixes the shape of the rule; the store half is
the only thing that proves the deck actually stopped serving the group.
"""
from pad import browse, facets


def test_settled_names_a_real_answer():
    for attr, groups in facets.SETTLED.items():
        assert attr in facets.ASKED, attr
        for source, value in groups.items():
            assert value in facets.values(attr) and value != facets.UNCLEAR


def test_settled_is_per_source_and_per_attribute():
    assert facets.settled("hf:lpc-4view") == ["edges"]
    assert facets.settled("reddit:PixelArt") == []
    # under a focus on an unsettled attribute the term has to vanish, or the
    # threshold becomes `0 < 1 - 1` and the deck serves nothing at all.
    assert facets.settled_sql(focus="dither") == "0"
    assert "hf:lpc-4view" in facets.settled_sql(focus="edges")


def test_the_deck_stops_asking_a_settled_group(db):
    src = dict(browse.q("SELECT id, source FROM images WHERE id IN (%s)" % ",".join(
        map(str, browse.label_queue("attrs", "edges", browse.worklist_stamp())))))
    assert src, "empty edges deck"
    assert not [i for i, s in src.items() if "edges" in facets.settled(s)]


def test_a_settled_group_still_owes_the_other_attributes(db):
    """`hf:lpc-4view` is settled on `edges` only - dropping it from the joint
    draw would cost three attributes to buy one (13/13 `no dithering` is a 0.79
    bound under a 0.94 base, docs/measured/attributes.md § 14au)."""
    ids = browse.label_queue("attrs", None, browse.worklist_stamp())
    lpc = [it for it in browse.label_details(ids) if it["settled"]]
    assert lpc, "no settled-group rows in the joint deck"
    assert all(it["settled"] == ["edges"] for it in lpc)

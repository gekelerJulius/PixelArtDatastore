"""A group whose answer is settled must leave the deck - and only that group.

The failure mode is not a wrong card, it is a silent one: a settled attribute
is never asked, so a row that still counts it as outstanding never enters
`JUDGED` and the cached 400 hand back the same twelve images (`label_save`'s
fourth door). Only the rule's shape is tested: the one settled group,
`hf:lpc-4view`, is wholly rejected now, so a deck test of it proves nothing.
"""
from pad import facets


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

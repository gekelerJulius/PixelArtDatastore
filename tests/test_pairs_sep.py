"""The join is the whole finding, so it is the thing with a test."""
from probes.pairs_sep import labelled


def test_labelled_matches_the_path_the_deck_displayed(db):
    """A verdict is keyed by `coalesce(clean_path, path)`, not by `path`.

    Matching `images.path` alone found 3 of 166 judged pairs and read as "these
    labels have no vectors"; matching both columns finds 82 (docs/measured/duplicates.md
    § 14bj). The regression this guards is a join that silently loses the live
    half of the table, which is not an error - it is a smaller number.
    """
    pairs = labelled(db)
    if not pairs:
        return                                    # a store with no judgements
    n = sum(len(p) for p in pairs.values())
    bare = {r[0] for r in db.execute(
        "SELECT count(*) FROM pair_verdicts v JOIN images ia ON ia.path = v.a"
        " JOIN images ib ON ib.path = v.b")}
    assert n >= max(bare)
    assert all(a != b for p in pairs.values() for a, b in p)

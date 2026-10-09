"""The benchmark's own scoring, on vectors whose answer is known.

Nothing here loads a model: `pad bench` is what runs the real thing. This is
the guard on the scoring maths, and in particular on the NaN trap — a model
that overflows its dtype used to score a perfect 1.000.
"""
import numpy as np
import pytest

from pad.bench import retrieval


def test_a_perfect_embedding_beats_a_random_one():
    lab = np.array(list("aabb"))
    good = np.eye(4, dtype=np.float32)[[0, 0, 1, 1]]
    assert retrieval(good, lab, k=2) == (1.0, 1.0)
    bad = np.eye(4, dtype=np.float32)[[0, 1, 0, 1]]
    assert retrieval(bad, lab, k=2)[0] == 0.0


def test_nan_vectors_are_refused_not_scored():
    """NaN sorts after the -inf that excludes an item from its own neighbours,
    so every item retrieves itself and a broken model scores 1.000. Say so."""
    lab = np.array(list("aabb"))
    with pytest.raises(AssertionError, match="NaN"):
        retrieval(np.full((4, 4), np.nan, np.float32), lab, k=2)


def test_subject_hit():
    from pad.bench import subject_hit
    # colour and "pixel art" are filler, so the subject still has to be named
    assert subject_hit("A pixel art red sword on grey", "sword")
    assert subject_hit("Pixelated knight riding a horse", "mounted knight")
    assert not subject_hit("Pixelated coffee mug", "priest")
    # a caption long enough names the subject by accident; the budget is what
    # stops florence2's 89 words beating qwen3-vl's five on that alone.
    long = "a grey background " * 8 + "with a sword"
    assert subject_hit(long, "sword")
    assert not subject_hit(long, "sword", budget=12)


def test_agreement_counts_sources_that_name_the_same_thing():
    from pad.bench import agreement
    cand = "A pixelated red sword on a grey background"
    assert agreement(cand, ["a sword held by a knight", "sword, weapon, red"]) == 2
    # colour alone is not agreement about the subject
    assert agreement(cand, ["a red pixelated blob"]) == 0
    # the candidate is read to its budget, the others whole
    assert agreement("a sword " + "filler " * 30 + "dragon", ["a dragon"]) == 0


def test_by_source_partitions_the_eval_set_and_reports_missing_as_zero(db):
    """The grouping and the coverage arithmetic, on a model with no captions.

    A model nothing has run scores 0 everywhere at coverage 0 — the trap is the
    opposite reading, where a missing caption is silently dropped instead of
    counted as a miss and an unrun model looks competitive on its two rows.
    """
    from pad.bench import by_source, evalset

    got = list(by_source(db, ["no-such-captioner"], n=200, source="opus"))
    assert len(got) > 1, "the opus set spans several sources"
    assert sum(n for _, n, _ in got) == len(evalset(db, 200, source="opus")[0])
    # nan, not 0, for a source none of whose rows has a written subject
    # (score_subjects scores only those) - hf:opengameart's one row, 2026-10
    assert all((sc[0] == 0.0 or sc[0] != sc[0]) and sc[1] == 0.0 for _, _, sc in got)


def test_judged_pairs_the_floor_and_the_difference():
    """The judge is faked with exact match, so every number is known: `good`
    names all four subjects, `bad` names the row before's, so it scores
    nothing and its floor - the next row's text against this row's label - all."""
    from pad.bench import judged
    truth = ["sword", "cat", "?", "tree; oak", "house"]
    cands = {"good": ["sword", "cat", "x", "oak", "house"],
             "bad": ["", "sword", "x", "cat", "tree"]}
    fake = lambda pairs: [t in l.split("; ") for t, l in pairs]  # noqa: E731
    good, bad = judged(cands, truth, ref="good", judge=fake)
    assert (good["n"], good["subj"], good["floor"]) == (4, 1.0, 0.0)   # '?' is not scored
    assert (bad["n"], bad["subj"], bad["cov"]) == (3, 0.0, 0.75)
    assert (bad["floor"], bad["floor_n"]) == (1.0, 3)   # each text is the row before's subject
    assert bad["diff"] == -1.0 and bad["diff_n"] == 3 and bad["diff_ci"] == (-1.0, -1.0)

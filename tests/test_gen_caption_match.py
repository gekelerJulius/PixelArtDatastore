import pytest

pytest.importorskip("nltk")
from pad.gen import caption_match as cc  # noqa: E402

VOCAB = {"dog", "cat", "person", "girl", "pigeon", "bird", "raincoat", "puddle", "fish", "wave"}


def test_same_is_kind_of_not_sibling():
    assert cc.same("pigeon", "bird") and cc.same("girl", "person")
    assert not cc.same("dog", "cat") and not cc.same("dog", "person")


def test_plan_keeps_florence2_only_when_it_agrees():
    ok = "The image shows a dog in a raincoat.  It stands in a puddle."
    assert cc.plan("A dog in a raincoat.", ok, ["dog"], VOCAB) == " ".join(ok.split())
    bad = "The image shows a fish. A wave and a puddle."
    assert cc.plan("A dog in a puddle.", bad, ["dog", "puddle"], VOCAB) == "It shows dog, puddle."
    assert cc.plan("A dog.", None, [], VOCAB) is None


def test_agrees_any_takes_any_source_but_only_florence2s_subject_against_tags():
    d = "The image shows a dog. A wave behind it."
    assert cc.agrees_any(d, ("", "Dog days"), [], VOCAB)  # no qwen3-vl title, the author's vouches
    assert cc.agrees_any(d, ("", ""), ["cat", "dog"], VOCAB)  # its subject is among the tags
    assert not cc.agrees_any(d, ("A cat.", ""), ["wave"], VOCAB)  # a side noun in the tags is not enough

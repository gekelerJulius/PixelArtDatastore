"""The answer log's resolver: offline, no store."""
from pad import answers


def test_the_newest_answer_weighs_double_the_oldest():
    assert answers.weights(1) == [1.0]
    assert answers.weights(3) == [1.0, 1.5, 2.0]
    s = answers.share(["true", "false"])
    assert abs(s["false"] - 2 / 3) < 1e-9
    assert answers.resolve(["true", "false"]) == "false"
    # three answers, two agreeing old ones against a newest: 2.5 vs 2
    assert answers.resolve(["a", "a", "b"]) == "a"


def test_only_a_change_of_side_acts():
    t = "v:reject_suspect"
    assert answers.effect(t, None, "false") == "retire"
    assert answers.effect(t, None, "true") == "restore"
    assert answers.effect(t, "true", "true") is None
    assert answers.effect(t, "true", "false") == "retire"
    assert answers.effect(t, "false", "true") == "restore manual"
    assert answers.effect(t, "false", None) == "restore manual"
    assert answers.effect("f:pref", "3", "4") is None
    assert answers.effect("f:pref", "1", "2") == "restore manual"
    assert answers.effect("f:pref", None, "notpix") == "retire"
    assert answers.effect("f:pref", "2", "notpix") == "retire"
    assert answers.effect("f:pref", "1", "notpix") is None
    assert answers.effect("medium", "pixel art", "borderline") == "retire"
    assert answers.effect("medium", "not pixel art", "borderline") is None
    assert answers.effect("f:style", None, "x") is None

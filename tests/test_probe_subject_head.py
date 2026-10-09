import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_subject_is_the_first_vocabulary_noun():
    import subject_head
    got = subject_head.subjects(["A pixel art depiction of a girl holding a sword.", "Nothing here."],
                                ["sword", "girl"], n_process=1)
    assert got.tolist() == [1, -1]

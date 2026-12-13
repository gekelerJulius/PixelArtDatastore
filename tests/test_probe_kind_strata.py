"""probes/kind_strata.py's arms and its weighted recall (entry 13). Nothing
reads the store."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_each_arm_drops_the_same_number_of_rows_and_only_its_own():
    from kind_strata import arms
    kind = np.array(["a"] * 20 + ["b"] * 20)
    strat = np.zeros(40, bool)
    strat[[0, 1, 2, 20]] = True                      # three a's and a b
    tr = np.arange(40)
    got = arms(tr, strat, kind, np.random.default_rng(0))
    assert len(got["all"]) == 40 and all(len(got[a]) == 36 for a in got if a != "all")
    assert not strat[got["no_stratum"]].any()
    # the other two keep every stratum row, and `no_matched` loses its kinds
    assert strat[got["no_uniform"]].sum() == strat[got["no_matched"]].sum() == 4
    assert (kind[got["no_matched"]] == "a").sum() == 17


def test_recall_is_per_kind_and_follows_the_weights():
    from kind_strata import recalls
    onehot = np.array([[1, 0], [1, 0], [0, 1]], float)
    ok = np.array([1, 0, 1], float)
    r = recalls(ok, onehot, np.array([[1, 1, 1], [2, 0, 1.0]]))
    assert r.tolist() == [[0.5, 1.0], [1.0, 1.0]]

from probes.best_of_n import pick


def test_pick_takes_the_best_seed_and_ties_go_to_seed_zero():
    assert list(pick([[3, 5, 5], [7, 5, 2], [7, 9, 2]])) == [1, 2, 0]

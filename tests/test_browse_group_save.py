"""Entry 16 part 2: what one group card writes. Offline - the store is a fake
that records statements, because the rule under test is which verdict each
member gets, not Postgres."""
import contextlib

from pad import browse_review, dupes


class FakeDB:
    def __init__(self):
        self.sql = []

    def execute(self, sql, args=()):
        self.sql.append((sql, args))
        return self

    def executemany(self, sql, rows):
        self.sql.append((sql, list(rows)))

    def fetchone(self):
        return None if "SELECT g.id" in self.sql[-1][0] else (77,)

    def fetchall(self):
        # the sequence-fold query: this fake has no other `frames` group
        return []

    def commit(self):
        pass


def test_group_save(monkeypatch):
    db, said = FakeDB(), []
    monkeypatch.setattr(browse_review, "writer", lambda: contextlib.nullcontext(db))
    monkeypatch.setattr(dupes, "judge", lambda d, a, b, kind, auto=None: said.append((b, kind)))
    browse_review.group_save({"seed": 1, "members": [
        {"id": 2, "auto": None, "odd": True},              # tapped: another image
        {"id": 3, "auto": "recolour-merged", "odd": False},  # a proof keeps its proof
        {"id": 4, "auto": "copy", "odd": False},
        {"id": 5, "auto": None, "odd": False},             # same drawing, unproved
        {"id": 6, "auto": "different canvas", "odd": False}]})
    assert said == [(2, "different"), (3, "recolour"), (4, "copy"), (5, "frame"), (6, "frame")]
    # only the frames join the group, with the seed
    assert db.sql[-1][1] == [(1, 77), (5, 77), (6, 77)]

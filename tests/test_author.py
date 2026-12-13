from pad import author


def test_key_is_one_per_person_and_site():
    assert author.key("reddit:PixelArt", "Bob") == author.key("reddit-authors", "bob ") \
        == ("reddit/bob", "person")
    assert author.key("pixilart", "Bob") == ("pixilart/bob", "person")
    assert author.key("reddit:PixelArt", "[deleted]") is None
    assert author.key("pixilart", "") is None
    assert author.key("freepixel", None, title="x") is None


def test_itch_and_spriters_come_from_the_page_and_title():
    assert author.key("itch", None, "https://zerie.itch.io/tiny-rpg") == ("itch/zerie", "person")
    listing = author.key("spriters", None, None, "Frank West - Tatsunoko vs. Capcom", "wii")
    asset = author.key("spriters", None, None, "Ippatsuman - Tatsunoko vs. Capcom - Wii")
    assert listing == asset == ("game/wii/tatsunoko vs. capcom", "game")
    assert author.key("spriters", None, None, "Estaven - The Last Sovereign - PC / Computer") \
        == ("game/pc_computer/the last sovereign", "game")


def test_credit_knows_a_reddit_handle():
    assert author.credit("u/Some_One") == "reddit/some_one"
    assert author.credit("@Zerie") == "credit/zerie"


def test_aliases_pick_one_name_for_a_chain():
    class Db:
        def execute(self, q):
            return [("b", "c"), ("a", "b"), ("x", "y")]
    got = author.aliases(Db())
    assert got["a"] == got["b"] == got["c"] == "a" and got["y"] == "x"


def test_when_reads_both_date_shapes():
    assert author._when("1790903591") == 1790903591.0
    assert author._when("2022-03-07 13:51:57") == 1646661117.0
    assert author._when(None) is None


def test_by_me_is_not_a_credit_to_someone_else():
    """"By me: (NeophiteByte)" reads to the model as a credit to NeophiteByte."""
    class Db:
        wrote = []

        def execute(self, q, p=()):
            other = '{"who": "other", "name": "X"}'
            return [(1, other, "up", "Squirrel Girl - By me: (X)"),
                    (2, other, "up", "Dwarf with Axe, by X"),
                    (3, other, "up", "I drew these, ideas by u/X")] if "SELECT" in q else []

        def executemany(self, q, rows):
            self.wrote += [(r[0], r[1]) for r in rows]

        def commit(self):
            pass
    db = Db()
    assert author.credits(db, names=True) == (1, 1)
    assert db.wrote == [(2, "uploader_is_artist"), (2, "author")]


def test_one_handle_on_two_sites_is_not_a_repost():
    class Db:
        facts, alias = [], []

        def execute(self, q, p=()):
            return [(1, "copy", 10, "reddit:PixelArt", "Bob", None, None, None, "100"),
                    (1, "copy", 11, "pixilart", "bob", None, None, None, "200"),
                    (2, "copy", 20, "reddit:PixelArt", "Bob", None, None, None, "100"),
                    (2, "copy", 21, "pixilart", "eve", None, None, None, "200"),
                    # a recolour: same handle merges, another's edit is no repost
                    (3, "variant", 30, "reddit:PixelArt", "Ann", None, None, None, "100"),
                    (3, "variant", 31, "pixeljoint", "ann", None, None, None, "200"),
                    (3, "variant", 32, "pixilart", "eve", None, None, None, "300"),
                    ] if "SELECT" in q else []

        def executemany(self, q, rows):
            if "author_alias" in q:
                self.alias += [r[:2] for r in rows]
            else:
                self.facts += [r[0] for r in rows]

        def commit(self):
            pass
    db = Db()
    assert author.reposts(db) == (1, 1, 2) and db.facts == [21]
    assert db.alias == [("pixeljoint/ann", "reddit/ann"), ("pixilart/bob", "reddit/bob")]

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

package app.kickscout

import android.os.Looper
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isRoot
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onLast
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.click
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.geometry.Offset
import app.kickscout.data.Scout
import app.kickscout.data.SnapshotCache
import app.kickscout.ui.App
import app.kickscout.ui.KickScoutTheme
import app.kickscout.ui.ScoutViewModel
import app.kickscout.ui.Settings
import app.kickscout.ui.Trade
import com.github.takahirom.roborazzi.ExperimentalRoborazziApi
import com.github.takahirom.roborazzi.RoborazziOptions
import com.github.takahirom.roborazzi.RoborazziTaskType
import com.github.takahirom.roborazzi.captureRoboImage
import mockwebserver3.MockResponse
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/** Drives the real screens and view model against the fake server; pictures land in build/screens. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], qualifiers = "w411dp-h891dp-xxhdpi")
class ScreenTest {
    @get:Rule val compose = createComposeRule()
    private val fake = FakeKickbase()
    private val files = MemoryFiles()
    private val session = MemoryStore()
    private val settings = object : Settings {
        override var league: String? = null
        override var alerts = false
    }

    @Before fun start() {
        app.kickscout.ui.clock = CAPTURED_AT
        fake.server.start()
    }
    @After fun stop() = fake.server.close()

    private fun launch(dark: Boolean = true): ScoutViewModel {
        val api = fake.api(session)
        val model = ScoutViewModel(api, Scout(api, CAPTURED_AT), fake.reader(api), SnapshotCache(files), settings, CAPTURED_AT)
        compose.setContent { KickScoutTheme(dark) { App(model) } }
        return model
    }

    /** Answers arrive on the main looper, which Robolectric only runs when told to. */
    private fun until(condition: () -> Boolean) {
        compose.waitUntil(20_000) {
            shadowOf(Looper.getMainLooper()).idle()
            condition()
        }
        compose.waitForIdle()
    }

    private fun logIn(model: ScoutViewModel, password: String = "right") {
        compose.onNodeWithText("Email").performTextInput("a@b.de")
        compose.onNodeWithText("Password").performTextInput(password)
        compose.onAllNodesWithText("Log in").onLast().performClick()
        until { !model.state.busy && (password != "right" || model.state.history != null) }
    }

    @OptIn(ExperimentalRoborazziApi::class)
    private fun shot(name: String) = compose.onAllNodes(isRoot()).onLast()
        .captureRoboImage("build/screens/$name.png", RoborazziOptions(taskType = RoborazziTaskType.Record))

    private fun open(model: ScoutViewModel, player: String) {
        model.open(player)
        until { model.state.page != null }
    }

    private fun walk(dark: Boolean, tag: String) {
        val model = launch(dark)
        compose.onAllNodesWithText("Log in").onLast().assertIsNotEnabled()
        logIn(model)
        compose.onNodeWithText("Sunday League").assertIsDisplayed()
        shot("$tag-today")
        compose.onNodeWithText("Buy").performClick()
        compose.onAllNodes(hasText("for an 80% chance", substring = true))[0].assertIsDisplayed()
        shot("$tag-buy")
        val best = model.state.snapshot!!.buy.first { it.listing!!.seller == null }
        compose.onAllNodesWithText(best.player.name)[0].performClick()
        until { model.state.page != null }
        compose.onNodeWithText("Value for money").assertIsDisplayed()
        shot("$tag-player")
        compose.onNodeWithText("Matches").performClick()
        compose.onNodeWithText("Average", substring = false).assertExists()
        shot("$tag-matches")
        compose.onNodeWithText("Value").performClick()
        compose.onNode(hasContentDescription("Market value from", substring = true)).performTouchInput { click(Offset(width * 0.4f, height / 2f)) }
        shot("$tag-value")
        compose.onNodeWithText("Bid").performClick()
        compose.waitForIdle()
        shot("$tag-bid")
    }

    @Test fun dark() = walk(dark = true, "dark")
    @Test fun light() = walk(dark = false, "light")

    @Test fun nothingIsBidWithoutAYes() {
        val model = launch()
        logIn(model)
        val target = model.state.snapshot!!.buy.first { it.listing!!.seller == null }
        val amount = target.player.marketValue + 123_000
        open(model, target.player.id)
        compose.onNodeWithText("Bid").performClick()
        compose.onNode(hasSetTextAction()).performTextReplacement("$amount")
        compose.onNodeWithText("Place bid").performScrollTo().performClick()
        shot("dark-confirm")
        compose.onNodeWithText("Cancel").performClick()
        assertEquals(0, fake.writes.size)
        compose.onNodeWithText("Place bid").performScrollTo().performClick()
        compose.onAllNodesWithText("Place bid").onLast().performClick()
        until { !model.state.trading && fake.writes.isNotEmpty() }
        assertEquals(listOf("POST /v4/leagues/77/market/${target.player.id}/offers {\"price\":$amount}"), fake.writes.toList())
        compose.onNodeWithText("Change bid", substring = true).assertIsDisplayed()
    }

    @Test fun aBidOutsideTheLimitsCannotBeSent() {
        val model = launch()
        logIn(model)
        open(model, model.state.snapshot!!.buy.first { it.listing!!.seller == null }.player.id)
        compose.onNodeWithText("Bid").performClick()
        compose.onNode(hasSetTextAction()).performTextReplacement("12")
        compose.onNodeWithText("Place bid").performScrollTo().assertIsNotEnabled()
        compose.onNodeWithText("Kickbase takes bids from", substring = true).assertExists()
    }

    @Test fun sellingToKickbase() {
        val model = launch()
        logIn(model)
        compose.onNodeWithText("Team").performClick()
        compose.onNodeWithText("Who to sell").performClick()
        shot("dark-sell")
        val target = model.state.snapshot!!.sell.first { it.owned!!.offers.isNotEmpty() }
        open(model, target.player.id)
        compose.onNodeWithText("Sell · 1 offer").performClick()
        compose.waitForIdle()
        shot("dark-offers")
        fake.nextWrite = MockResponse(code = 400, body = """{"err":1,"errMsg":"Market is closed"}""")
        compose.onNodeWithText("Sell to Kickbase now", substring = true).performScrollTo().performClick()
        compose.onNodeWithText("Sell now").performClick()
        until { !model.state.trading }
        compose.onNodeWithText("Not done: Market is closed").assertIsDisplayed()
        assertEquals(1, fake.writes.size)
        assertEquals(fake.squad.size, model.state.snapshot!!.sell.size)
    }

    @Test fun savingTheLineup() {
        val model = launch()
        logIn(model)
        compose.onNodeWithText("Your line-up has 10 of 11 players").performClick()
        shot("dark-lineup")
        compose.onNodeWithText("Use this line-up in Kickbase").performScrollTo().performClick()
        shot("dark-lineup-confirm")
        assertEquals(0, fake.writes.size)
        compose.onNodeWithText("Set line-up").performClick()
        until { !model.state.trading && fake.writes.isNotEmpty() }
        val eleven = model.state.snapshot!!.eleven!!
        val ids = eleven.picks.joinToString(",") { "\"${it.player.id}\"" }
        assertEquals(listOf("""POST /v4/leagues/77/lineup {"type":"${eleven.formation}","players":[$ids]}"""), fake.writes.toList())
        compose.onNodeWithText("These eleven are already set in Kickbase.").assertExists()
    }

    @Test fun opensWithTheLastStateAndTradesOnlyOnceUpdated() {
        val first = launch()
        logIn(first)
        fake.broken = Regex(".") // Offline.
        val api = fake.api(session)
        val second = ScoutViewModel(api, Scout(api, CAPTURED_AT), fake.reader(api), SnapshotCache(files), settings, CAPTURED_AT)
        until { !second.state.busy }
        assertEquals(first.state.snapshot!!.all.map { it.player to it.card }, second.state.snapshot!!.all.map { it.player to it.card })
        assertFalse(second.state.fresh)
        second.trade(Trade.QuickSell(second.state.snapshot!!.sell[0].player.id))
        assertEquals(0, fake.writes.size)
        fake.broken = null
        second.resumed()
        until { second.state.fresh && !second.state.busy }
        second.logout()
        assertTrue(files.files.keys.none { it.startsWith("snapshot") })
    }

    @Test fun sortingTheMarket() {
        val model = launch()
        logIn(model)
        compose.onNodeWithText("Buy").performClick()
        compose.onNodeWithText("Best score").performClick()
        compose.onNodeWithText("Ending first").performClick()
        val first = model.state.snapshot!!.buy.minBy { it.listing!!.expiresAt!! }.player
        compose.onAllNodesWithText(first.name)[0].assertIsDisplayed()
        shot("dark-sorted")
    }

    @Test fun lineupRivalsAndSearch() {
        val model = launch()
        logIn(model)
        compose.onNodeWithText("Rivals").performClick()
        compose.onNodeWithText("me (you)").assertExists()
        shot("dark-league")
        compose.onNodeWithText("Rival 2").performClick()
        shot("dark-rival")
        assertTrue(model.state.history!!.rivals.single { it.id == "2" }.squad.isNotEmpty())
        compose.onNodeWithContentDescription("Back to the league").performClick()
        compose.onNodeWithText("Find").performClick()
        compose.onNode(hasSetTextAction()).performTextInput("zzz")
        compose.onNodeWithText("Nobody matches these filters.").assertIsDisplayed()
        val stranger = model.state.snapshot!!.all.first { it.card.estimated }.player.id
        open(model, stranger)
        until { model.state.snapshot!!.all.none { it.player.id == stranger && it.card.estimated } }
        compose.onNodeWithContentDescription("Add to watchlist").performClick()
        until { stranger in model.state.snapshot!!.watched }
        compose.onNodeWithContentDescription("Back").performClick()
        compose.onNodeWithText("zzz").assertExists()
    }

    @Test fun wrongPasswordIsExplained() {
        logIn(launch(), "wrong")
        compose.onNodeWithText("did not accept", substring = true).assertIsDisplayed()
    }

    @Test
    @Config(sdk = [26], qualifiers = "w320dp-h640dp-xhdpi", fontScale = 1.5f)
    fun smallPhoneWithLargeText() {
        val model = launch()
        logIn(model)
        shot("small-today")
        compose.onNodeWithText("Team").performClick()
        shot("small-lineup")
        compose.onNodeWithText("Buy").performClick()
        shot("small-buy")
        open(model, model.state.snapshot!!.buy[1].player.id)
        shot("small-player")
    }
}

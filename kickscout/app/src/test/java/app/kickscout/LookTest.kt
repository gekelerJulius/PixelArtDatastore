package app.kickscout

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.click
import androidx.compose.ui.test.hasAnyDescendant
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onLast
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performScrollToIndex
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.performTouchInput
import app.kickscout.ui.Settings
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/** Takes a picture of every view, for a person to look at: both themes, a small phone with large text, whole pages and a tablet. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], qualifiers = "w411dp-h891dp-xxhdpi")
class LookTest : AppTest() {
    /** The part of a list below the first screen. */
    private fun scroll(to: Int) = compose.onAllNodes(hasScrollToNodeAction())[0].performScrollToIndex(to)

    private fun section(name: String) =
        compose.onNode(SemanticsMatcher.keyIsDefined(SemanticsProperties.Selected) and (hasText(name) or hasContentDescription(name))).performScrollTo().performClick()

    private fun tour(tag: String, dark: Boolean, small: Boolean = false) {
        fake.live = true
        val model = launch(dark)
        shot("$tag-login")
        logIn(model, "wrong")
        shot("$tag-login-error")
        compose.onNodeWithText("Password").performTextReplacement("right")
        compose.onNodeWithText("Email").performTextReplacement("a@b.de")
        compose.onAllNodesWithText("Log in").onLast().performScrollTo().performClick()
        until { !model.state.busy && model.state.history != null }
        val market = model.state.snapshot!!
        compose.onNodeWithText("Sunday League").assertIsDisplayed()
        shot("$tag-today")
        compose.onAllNodes(hasScrollToNodeAction())[0].performScrollToNode(hasContentDescription("About: Best transfers"))
        compose.onNodeWithContentDescription("About: Best transfers").performClick()
        shot("$tag-info")
        compose.onNodeWithText("Got it").performScrollTo().performClick()
        scroll(8)
        shot("$tag-today-2")
        compose.onNodeWithContentDescription("Settings").performClick()
        shot("$tag-settings")
        compose.onNodeWithText("Score check").performScrollTo().performClick()
        shot("$tag-check-before")
        compose.onNodeWithText("Start check").performClick()
        until { model.state.learning == null && model.state.learned != null && model.state.forecasts.isNotEmpty() }
        shot("$tag-check")
        compose.onNodeWithContentDescription("Back").performClick()
        compose.onAllNodes(hasScrollToNodeAction())[0].performScrollToNode(hasContentDescription("In your squad, worth", substring = true))
        scroll(20)
        shot("$tag-today-3")
        scroll(0)
        compose.onNodeWithText("Compare").performClick()
        shot("$tag-compare-empty")
        compose.onNodeWithContentDescription("Back").performClick()
        compose.onNodeWithText("Profit").performClick()
        shot("$tag-profit")
        compose.onNodeWithContentDescription("Back").performClick()

        tap("Buy")
        shot("$tag-buy")
        compose.onNodeWithText("Best score").performClick()
        shot("$tag-sort")
        compose.onNodeWithText("Value forecast").performClick()
        compose.onNodeWithContentDescription("My bids").performScrollTo()
        shot("$tag-buy-forecast")
        tap("Find")
        shot("$tag-find")
        compose.onNode(hasSetTextAction()).performTextInput("zzz")
        shot("$tag-find-nobody")
        compose.onNodeWithText("Clear filters").performClick()

        tap("Team")
        shot("$tag-lineup")
        if (!small) scroll(3)
        shot("$tag-bench")
        compose.onNodeWithText("Save line-up").performClick()
        shot("$tag-lineup-confirm")
        compose.onNodeWithText("Cancel").performClick()
        tap("Sell")
        shot("$tag-sell")

        tap("Rivals")
        shot("$tag-season")
        compose.onNodeWithText("Rival 2").performScrollTo().performClick()
        shot("$tag-rival")
        compose.onNodeWithContentDescription("Back").performClick()
        tap("Matchday")
        until { model.state.live != null }
        shot("$tag-matchday")
        compose.onNode(hasScrollToNodeAction() and hasAnyDescendant(hasText("Matchday 25"))).performScrollToNode(hasText("me (you)"))
        compose.onNodeWithText("me (you)").performClick()
        shot("$tag-matchday-open")

        val best = market.buy.first { it.listing!!.seller == null }
        open(model, best.player.id)
        shot("$tag-player")
        compose.onNodeWithText("Next opponents").performScrollTo()
        compose.onNodeWithText("Opponents").performClick()
        shot("$tag-player-2")
        section("Matches")
        shot("$tag-matches")
        section("Value")
        compose.onNode(hasContentDescription("Market value from", substring = true)).performScrollTo().performTouchInput { click(Offset(width * 0.4f, height / 2f)) }
        shot("$tag-value")
        section("Transfers")
        shot("$tag-transfers")
        compose.onNodeWithText("Bid").performClick()
        compose.waitForIdle()
        shot("$tag-bid")
        compose.onNodeWithText("80%").performScrollTo().performClick()
        shot("$tag-bid-80")
        compose.onNodeWithContentDescription("About: Win chance").performScrollTo().performClick()
        compose.onNodeWithText("Got it").performScrollTo().performClick()
        compose.onNodeWithText("Place bid").performScrollTo().performClick()
        compose.onNodeWithText("Cancel").performClick()
        model.close()
        compose.waitForIdle()

        open(model, market.sell.first { it.owned!!.offers.isNotEmpty() }.player.id)
        shot("$tag-own-player")
        compose.onNodeWithText("Sell · 1 offer").performClick()
        compose.waitForIdle()
        shot("$tag-offer")
        model.close()
        compose.waitForIdle()

        open(model, best.player.id)
        compose.onNodeWithContentDescription("Compare").performClick()
        compose.onNodeWithText("Choose").performClick()
        shot("$tag-pick")
        compose.onAllNodes(hasText(market.buy[1].player.name) and !hasSetTextAction()).onLast().performClick()
        compose.waitForIdle()
        shot("$tag-compare")
        compose.onNodeWithContentDescription("Back").performClick()

        fake.broken = Regex(".")
        model.refresh()
        until { !model.state.busy }
        shot("$tag-offline")
    }

    @Test fun dark() = tour("dark", dark = true)
    @Test fun light() = tour("light", dark = false)

    @Test
    @Config(sdk = [26], qualifiers = "w320dp-h640dp-xhdpi", fontScale = 1.5f)
    fun smallPhoneWithLargeText() = tour("small", dark = false, small = true)

    /** Whole pages at once, and the width of a tablet. */
    @Test
    @Config(qualifiers = "w800dp-h1280dp-xhdpi")
    fun tablet() {
        val model = launch(dark = false)
        logIn(model)
        shot("tablet-today")
        tap("Team")
        shot("tablet-lineup")
        open(model, model.state.snapshot!!.buy[0].player.id)
        shot("tablet-player")
    }

    @Test fun loading() {
        fake.delay = 2_000
        val model = launch()
        compose.onNodeWithText("Email").performTextInput("a@b.de")
        compose.onNodeWithText("Password").performTextInput("right")
        compose.onAllNodesWithText("Log in").onLast().performClick()
        until { model.state.loggedIn && model.state.league != null }
        shot("dark-loading")
    }
}

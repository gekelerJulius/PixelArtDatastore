package app.kickscout

import android.os.Looper
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isRoot
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onLast
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import app.kickscout.data.Scout
import app.kickscout.ui.KickScoutTheme
import app.kickscout.ui.LoginScreen
import app.kickscout.ui.ScoutScreen
import app.kickscout.ui.ScoutViewModel
import com.github.takahirom.roborazzi.ExperimentalRoborazziApi
import com.github.takahirom.roborazzi.RoborazziOptions
import com.github.takahirom.roborazzi.RoborazziTaskType
import com.github.takahirom.roborazzi.captureRoboImage
import org.junit.After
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

    @Before fun start() = fake.server.start()
    @After fun stop() = fake.server.close()

    private fun launch(dark: Boolean): ScoutViewModel {
        val api = fake.api(MemoryStore())
        val model = ScoutViewModel(api, Scout(api, CAPTURED_AT), { null }, {})
        compose.setContent {
            KickScoutTheme(dark) {
                if (model.state.loggedIn) {
                    ScoutScreen(model.state, model::refresh, model::choose, model::logout, model::complete)
                } else LoginScreen(model.state.busy, model.state.error, model::login)
            }
        }
        return model
    }

    /** Answers arrive on the main looper, which Robolectric only runs when told to. */
    private fun settle(model: ScoutViewModel) = compose.waitUntil(20_000) {
        shadowOf(Looper.getMainLooper()).idle()
        !model.state.busy
    }

    private fun logIn(model: ScoutViewModel, password: String = "right") {
        compose.onNodeWithText("Email").performTextInput("a@b.de")
        compose.onNodeWithText("Password").performTextInput(password)
        compose.onAllNodesWithText("Log in").onLast().performClick()
        settle(model)
    }

    @OptIn(ExperimentalRoborazziApi::class)
    private fun shot(name: String) = compose.onAllNodes(isRoot()).onLast()
        .captureRoboImage("build/screens/$name.png", RoborazziOptions(taskType = RoborazziTaskType.Record))

    private fun walk(dark: Boolean, tag: String) {
        val model = launch(dark)
        compose.onAllNodesWithText("Log in").onLast().assertIsNotEnabled()
        shot("$tag-login")
        logIn(model)
        compose.onNodeWithText("Sunday League").assertIsDisplayed()
        shot("$tag-buy")
        val best = model.state.snapshot!!.buy.first().player.name
        compose.onAllNodesWithText(best)[0].performClick()
        compose.onNodeWithText("Value for money").assertIsDisplayed()
        shot("$tag-detail")
        model.state.snapshot!!.let { check(it.buy.isNotEmpty()) }
    }

    @Test fun dark() = walk(dark = true, "dark")
    @Test fun light() = walk(dark = false, "light")

    @Test fun sellAndAll() {
        val model = launch(dark = true)
        logIn(model)
        compose.onNodeWithText("Sell").performClick()
        compose.onAllNodes(hasText("since you bought him", substring = true))[0].assertIsDisplayed()
        shot("dark-sell")
        compose.onNodeWithText("All players").performClick()
        shot("dark-all")
        val estimate = model.state.snapshot!!.all.first { it.card.estimated }
        model.complete(estimate)
        settle(model)
        check(model.state.snapshot!!.all.none { it.player.id == estimate.player.id && it.card.estimated })
    }

    @Test fun wrongPasswordIsExplained() {
        logIn(launch(dark = true), "wrong")
        compose.onNodeWithText("did not accept", substring = true).assertIsDisplayed()
    }

    @Test
    @Config(sdk = [26], qualifiers = "w320dp-h640dp-xhdpi", fontScale = 1.5f)
    fun smallPhoneWithLargeText() {
        logIn(launch(dark = true))
        shot("small-buy")
    }
}

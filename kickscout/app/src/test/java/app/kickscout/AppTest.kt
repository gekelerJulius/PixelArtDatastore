package app.kickscout

import android.os.Looper
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onLast
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import app.kickscout.data.Learner
import app.kickscout.data.Scout
import app.kickscout.data.SnapshotCache
import app.kickscout.ui.App
import app.kickscout.ui.KickScoutTheme
import app.kickscout.ui.ScoutViewModel
import app.kickscout.ui.Settings
import com.github.takahirom.roborazzi.ExperimentalRoborazziApi
import com.github.takahirom.roborazzi.RoborazziOptions
import com.github.takahirom.roborazzi.RoborazziTaskType
import com.github.takahirom.roborazzi.captureScreenRoboImage
import java.time.Instant
import org.junit.After
import org.junit.Before
import org.junit.Rule
import org.robolectric.Shadows.shadowOf

/** The real screens and view model against the fake server; pictures land in build/screens. */
abstract class AppTest {
    @get:Rule val compose = createComposeRule()
    protected val fake = FakeKickbase()
    protected val files = MemoryFiles()
    protected val session = MemoryStore()
    class Memory : Settings {
        override var league: String? = null
        override var alerts = false
        override val reminders = mutableSetOf<String>()
        var endsAt: Instant? = null
        override fun remind(player: String, name: String, ends: Instant?) {
            endsAt = ends
            if (ends != null) reminders += player else reminders -= player
        }
    }
    protected val settings = Memory()

    @Before fun start() {
        app.kickscout.ui.clock = CAPTURED_AT
        fake.server.start()
    }
    @After fun stop() = fake.server.close()

    protected fun viewModel(): ScoutViewModel {
        val api = fake.api(session)
        val learner = Learner(api, files, CAPTURED_AT)
        return ScoutViewModel(api, Scout(api, CAPTURED_AT, learner::weights), fake.reader(api), SnapshotCache(files), settings, learner, CAPTURED_AT)
    }

    protected fun launch(dark: Boolean = true): ScoutViewModel {
        val model = viewModel()
        compose.setContent { KickScoutTheme(dark) { App(model) } }
        return model
    }

    /** Answers arrive on the main looper, which Robolectric only runs when told to. */
    protected fun until(condition: () -> Boolean) {
        compose.waitUntil(20_000) {
            shadowOf(Looper.getMainLooper()).idle()
            condition()
        }
        compose.waitForIdle()
    }

    protected fun logIn(model: ScoutViewModel, password: String = "right") {
        compose.onNodeWithText("Email").performTextInput("a@b.de")
        compose.onNodeWithText("Password").performTextInput(password)
        compose.onAllNodesWithText("Log in").onLast().performClick()
        until { !model.state.busy && (password != "right" || model.state.history != null) }
    }

    @OptIn(ExperimentalRoborazziApi::class)
    protected fun shot(name: String) {
        compose.waitForIdle()
        // The whole screen: sheets, menus and questions are windows of their own.
        captureScreenRoboImage("build/screens/$name.png", RoborazziOptions(taskType = RoborazziTaskType.Record))
    }

    protected fun open(model: ScoutViewModel, player: String) {
        model.open(player)
        until { model.state.page != null }
    }

    /** A tab at the bottom or a segment at the top; the same word can also stand elsewhere on the page. */
    protected fun tap(name: String) {
        compose.onNode(SemanticsMatcher.keyIsDefined(SemanticsProperties.Selected) and (hasText(name) or hasContentDescription(name))).performClick()
        compose.waitForIdle()
    }

    protected fun settings() = compose.onNodeWithContentDescription("Settings").performClick()
}

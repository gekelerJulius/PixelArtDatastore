package app.kickscout

import androidx.compose.ui.text.AnnotatedString
import app.kickscout.data.BudgetDto
import app.kickscout.data.LeagueDto
import app.kickscout.data.Scout
import app.kickscout.data.Session
import app.kickscout.data.Snapshot
import app.kickscout.data.TaskKind
import app.kickscout.data.alerts
import app.kickscout.data.gain
import app.kickscout.data.ideas
import app.kickscout.data.lineupChange
import app.kickscout.data.tasks
import app.kickscout.score.BestEleven
import app.kickscout.ui.Thousands
import app.kickscout.ui.money
import java.time.Duration
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/** What the app recommends and announces. */
class AdviceTest {
    private val fake = FakeKickbase()
    private val now = CAPTURED_AT.instant()
    private val api by lazy { fake.api(MemoryStore(Session("t1", "r1", "42"))) }

    @Before fun start() = fake.server.start()
    @After fun stop() = fake.server.close()

    private fun load(): Snapshot = runBlocking { Scout(api, CAPTURED_AT).load(LeagueDto("77", "Sunday League", "1", 1)) }
    private fun Snapshot.kinds() = tasks(null, now, ::money).map { it.kind }

    @Test fun ideasAreAffordableAndKeepTheirPromise() {
        val snapshot = load()
        val model = runBlocking { fake.reader(api).read(snapshot) }.model
        val ideas = snapshot.ideas(model)
        assertTrue(ideas.isNotEmpty())
        assertEquals(ideas.map { it.gain }.sortedDescending(), ideas.map { it.gain })
        for (idea in ideas) {
            assertTrue(snapshot.budget.afterBids!! + (idea.sell?.player?.marketValue ?: 0) >= idea.price)
            assertTrue(idea.price >= idea.buy.player.marketValue)
            // Recomputed from the squad the user would then have.
            val then = snapshot.sell.filter { it != idea.sell } + idea.buy
            val gain = BestEleven.of(then.map { it.player to it.card }, 5)!!.expected -
                BestEleven.of(snapshot.sell.map { it.player to it.card }, 5)!!.expected
            assertEquals(gain, idea.gain)
        }
        assertTrue("no money, no ideas", snapshot.copy(budget = BudgetDto(-900_000_000, -900_000_000)).ideas(model).isEmpty())
    }

    @Test fun aBenchPlayerAddsNothing() {
        val snapshot = load()
        assertEquals(0, snapshot.gain(snapshot.all.last { it.owned == null && it.listing != null }.let { it.copy(player = it.player.copy(averagePoints = 0)) }))
    }

    @Test fun tasksNameWhatIsWrong() {
        val snapshot = load()
        assertEquals(listOf(TaskKind.OFFER, TaskKind.LINEUP), snapshot.kinds())
        assertTrue(TaskKind.MONEY in snapshot.copy(budget = BudgetDto(-1, -1)).kinds())
        assertTrue(TaskKind.MONEY in snapshot.copy(budget = BudgetDto(5, -1)).kinds())
        fake.lineup = snapshot.eleven!!.picks.map { it.player.id }
        val set = load()
        assertEquals(0, set.lineupChange()!!.gain)
        assertEquals(listOf(TaskKind.OFFER), set.kinds())
    }

    @Test fun aLowBidIsPointedOut() {
        val target = load().buy.first { it.listing!!.seller == null && it.player.marketValue > 2_000_000 }.player
        fake.bids[target.id.toInt()] = target.marketValue
        val snapshot = load()
        val model = runBlocking { fake.reader(api).read(snapshot) }.model
        assertEquals(target.id, snapshot.tasks(model, now, ::money).single { it.kind == TaskKind.BID }.player)
    }

    @Test fun alertsWaitForTheDayBeforeKickoff() {
        val snapshot = load()
        assertEquals(25, snapshot.matchday!!.day)
        val early = snapshot.matchday.kickoff.minus(Duration.ofHours(30))
        val late = snapshot.matchday.kickoff.minus(Duration.ofHours(20))
        assertFalse(snapshot.alerts(early, ::money).any { it.kind == TaskKind.LINEUP })
        assertTrue(snapshot.alerts(late, ::money).any { it.kind == TaskKind.LINEUP })
        // The watchlist player on the market is announced, and by the same key on the next check.
        val listed = snapshot.alerts(now, ::money).filter { it.kind == TaskKind.LISTED }
        assertTrue(listed.any { it.player == "${fake.market[2].id}" })
        assertEquals(listed.map { it.key }, load().alerts(now, ::money).filter { it.kind == TaskKind.LISTED }.map { it.key })
    }

    @Test fun theCursorSurvivesThousandsSeparators() {
        for (text in listOf("", "1", "123", "1234", "1234567")) {
            val result = Thousands.filter(AnnotatedString(text))
            assertEquals(if (text.isEmpty()) "€" else "€%,d".format(java.util.Locale.US, text.toLong()), result.text.text)
            for (i in 0..text.length) assertEquals(i, result.offsetMapping.transformedToOriginal(result.offsetMapping.originalToTransformed(i)))
            for (i in 0..result.text.length) assertTrue(result.offsetMapping.transformedToOriginal(i) in 0..text.length)
        }
    }
}

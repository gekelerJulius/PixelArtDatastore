package app.kickscout

import app.kickscout.data.AuthException
import app.kickscout.data.LeagueDto
import app.kickscout.data.PerformanceDto
import app.kickscout.data.PlayerDto
import app.kickscout.data.Scout
import app.kickscout.data.Session
import app.kickscout.data.TeamDto
import app.kickscout.data.ValueHistoryDto
import app.kickscout.score.Factor
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.IOException

class KickbaseTest {
    private val fake = FakeKickbase()
    private val store = MemoryStore(Session("t1", "r1", "42"))
    private val league = LeagueDto("77", "Sunday League", "1", 1)

    @Before fun start() = fake.server.start()
    @After fun stop() = fake.server.close()

    private fun load() = runBlocking { Scout(fake.api(store), CAPTURED_AT).load(league) }

    @Test fun readsTheCapturedPayloads() {
        val json = fake.api(store).json
        val team = json.decodeFromString(TeamDto.serializer(), resource("teamprofile"))
        assertEquals(556497951L, team.squadValue)
        assertEquals(181, team.players.first { it.lastName == "Kimmich" }.averagePoints)
        val matches = json.decodeFromString(PerformanceDto.serializer(), resource("performance")).seasons.last().matches
        assertEquals(24, matches.count { it.matchStatus == 2 })
        assertEquals("108'", matches.first { it.day == 17 }.minutes)
        assertEquals("Calf problems - misses BMG (H)", json.decodeFromString(PlayerDto.serializer(), resource("player")).statusText)
        assertTrue(json.decodeFromString(ValueHistoryDto.serializer(), resource("marketvalue")).points.size > 30)
    }

    @Test fun loginKeepsTheTokensAndReportsARefusal() = runBlocking {
        store.session = null
        val api = fake.api(store)
        assertThrows(AuthException::class.java) { runBlocking { api.login("a@b.de", "wrong") } }
        assertNull(store.session)
        api.login(" a@b.de ", "right")
        assertEquals(Session("t1", "r1", "42"), store.session)
        assertEquals(listOf("77"), api.leagues().map { it.id })
    }

    @Test fun ranksMarketAndSquad() {
        val snapshot = load()
        assertEquals(0, snapshot.gaps)
        assertEquals(fake.market.map { "${it.id}" }.toSet(), snapshot.buy.map { it.player.id }.toSet())
        assertEquals(fake.squad.map { "${it.id}" }.toSet(), snapshot.sell.map { it.player.id }.toSet())
        assertEquals(snapshot.buy.map { it.card.total }.sortedDescending(), snapshot.buy.map { it.card.total })
        assertEquals(snapshot.sell.map { it.card.sell }.sortedDescending(), snapshot.sell.map { it.card.sell })
        assertTrue((snapshot.buy + snapshot.sell).none { it.card.estimated })
        assertEquals(fake.players.size, snapshot.all.size)
        // The manager's asking price counts, not the market value.
        assertEquals(fake.market[0].value * 3 / 2, snapshot.buy.first { it.player.id == "${fake.market[0].id}" }.price)
        assertTrue(snapshot.sell.first { it.player.position == 1 }.owned!!.needed)
        val buys = snapshot.buy.map { it.card.total }
        println("buy $buys sell ${snapshot.sell.map { it.card.sell }} requests ${fake.requests.size}")
        assertTrue("scores should tell players apart: $buys", buys.max() - buys.min() > 25)
    }

    @Test fun takesTheNextFiveFixturesFromTheRealSchedule() {
        val bayern = load().all.first { it.player.teamId == "2" }.card.fixtures
        assertEquals(listOf(25, 26, 27, 28, 29), bayern.map { it.fixture.day })
    }

    @Test fun parallelExpiryRefreshesOnce() {
        fake.validToken = "none"
        load()
        assertEquals(1, fake.requests.count { it.endsWith("refreshtokens") })
        assertEquals("t2", store.session?.token)
    }

    @Test fun aDeadSessionLogsOut() {
        fake.validToken = "none"; fake.refreshable = false
        assertThrows(AuthException::class.java) { load() }
        assertNull(store.session)
    }

    @Test fun oneBrokenClubOrPlayerDoesNotStopTheRest() {
        fake.broken = Regex("teams/2/|players/${fake.market[1].id}/performance")
        val snapshot = load()
        assertEquals(2, snapshot.gaps)
        assertEquals(fake.market.size, snapshot.buy.size)
        assertTrue(snapshot.buy.first { it.player.id == "${fake.market[1].id}" }.card.estimated)
    }

    @Test fun aBrokenMarketIsAnError() {
        fake.broken = Regex("/market$")
        assertThrows(IOException::class.java) { load() }
    }

    @Test fun worksWithoutMembership() {
        fake.member = false
        val card = load().buy.first { it.player.marketValue > 1_000_000 }
        assertEquals(7000L, card.player.weekChange)
        assertNotNull(card.card.factors.find { it.factor == Factor.STARTS })
    }

    @Test fun openingAnyPlayerCompletesHisScore() = runBlocking {
        val scout = Scout(fake.api(store), CAPTURED_AT)
        val snapshot = scout.load(league)
        val other = snapshot.all.first { it.card.estimated }
        val full = scout.complete(snapshot, other).all.first { it.player.id == other.player.id }
        assertFalse(full.card.estimated)
        assertNotNull(full.player.history)
    }
}

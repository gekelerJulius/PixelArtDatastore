package app.kickscout

import app.kickscout.data.LeagueDto
import app.kickscout.data.RefusedException
import app.kickscout.data.Scout
import app.kickscout.data.Session
import app.kickscout.data.Snapshot
import app.kickscout.data.UncertainException
import app.kickscout.score.BestEleven
import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.SocketEffect
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.IOException
import java.time.Clock
import java.time.Duration

/** Whatever touches the user's money, and what is learned from the league's past. */
class TradeTest {
    private val fake = FakeKickbase()
    private val store = MemoryStore(Session("t1", "r1", "42"))
    private val league = LeagueDto("77", "Sunday League", "1", 1)
    private val api by lazy { fake.api(store) }
    private val scout by lazy { Scout(api, CAPTURED_AT) }

    @Before fun start() = fake.server.start()
    @After fun stop() = fake.server.close()

    private fun load(previous: Snapshot? = null) = runBlocking { scout.load(league, previous) }

    @Test fun callsAreTheOnesTheWebClientMakes() = runBlocking {
        api.bid("77", "5", 1_234_567); api.withdrawBid("77", "5", "o1"); api.list("77", "6", 900_000); api.unlist("77", "6")
        api.quickSell("77", "7"); api.acceptOffer("77", "8", "o2"); api.declineOffer("77", "8", "o3")
        api.watch("77", "9", true); api.watch("77", "9", false)
        assertEquals(
            listOf(
                """POST /v4/leagues/77/market/5/offers {"price":1234567}""", "DELETE /v4/leagues/77/market/5/offers/o1",
                """POST /v4/leagues/77/market {"pi":"6","prc":900000}""", "DELETE /v4/leagues/77/market/6",
                "POST /v4/leagues/77/market/7/sell", "POST /v4/leagues/77/market/8/offers/o2/accept",
                "POST /v4/leagues/77/market/8/offers/o3/decline",
                "POST /v4/leagues/77/scoutedplayers/9", "DELETE /v4/leagues/77/scoutedplayers/9",
            ),
            fake.writes.toList(),
        )
    }

    @Test fun aFailedSaleIsNeverSentTwice() {
        fake.nextWrite = MockResponse(code = 503)
        assertThrows(UncertainException::class.java) { runBlocking { api.quickSell("77", "7") } }
        fake.nextWrite = MockResponse.Builder().onResponseStart(SocketEffect.CloseSocket()).build()
        assertThrows(UncertainException::class.java) { runBlocking { api.quickSell("77", "8") } }
        assertEquals(2, fake.writes.size)
    }

    @Test fun refusalsKeepKickbasesOwnWords() {
        // Kickbase refuses with an error status or with HTTP 200 and an error inside.
        for (code in listOf(400, 200)) {
            fake.nextWrite = MockResponse(code = code, body = """{"err":5010,"errMsg":"Not enough budget"}""")
            val error = assertThrows(RefusedException::class.java) { runBlocking { api.bid("77", "5", 1) } }
            assertEquals("Not enough budget", error.message)
        }
    }

    @Test fun anExpiredLoginIsRenewedAndTheBidSentOnce() = runBlocking {
        fake.validToken = "none"
        api.bid("77", "5", 1_000_000)
        assertEquals(1, fake.writes.size)
    }

    @Test fun aBidShowsUpAfterACheapReload() {
        val before = load()
        val target = before.buy.first { it.listing!!.seller == null }
        runBlocking { api.bid("77", target.player.id, 2_000_000) }
        fake.requests.clear()
        val after = load(before)
        val listing = after.buy.first { it.player.id == target.player.id }.listing!!
        assertEquals(2_000_000L, listing.myOffer)
        assertNotNull(listing.myOfferId)
        assertTrue("${fake.requests}", fake.requests.size < 8)
        assertEquals(before.buy.map { it.card.total }, after.buy.map { it.card.total })
    }

    @Test fun offersOnMyPlayersArrive() {
        val snapshot = load()
        val listed = snapshot.sell.filter { it.owned!!.listed }
        assertEquals(listOf("Rival 3"), listed.single().owned!!.offers.map { it.userName })
        assertTrue("my own listing is not for me to buy", snapshot.buy.none { it.player.id == listed.single().player.id })
    }

    @Test fun learnsFromTheLeagueAndRemembers() = runBlocking {
        val files = MemoryFiles()
        val snapshot = load()
        val first = fake.reader(api, files).read(snapshot)
        assertEquals(fake.deals.count { it.manager != 42 }, first.auctions)
        assertNotNull(first.model)
        // Premiums in the fake league run from 2% to 26%, mostly at the low end.
        val price = first.model!!.priceFor(0.8, 10_000_000, 0.5)!!
        assertTrue("$price", price in 10_300_000..12_600_000)
        val me = first.rivals.single { it.me }
        assertEquals(50_000_000 - fake.deals.filter { it.manager == 42 && it.date.toString() > "2025-07" }.sumOf { if (it.type == 1) it.price else -it.price }, me.money)
        fake.requests.clear()
        val second = fake.reader(api, files).read(snapshot)
        assertEquals(first.auctions, second.auctions)
        assertEquals(0, fake.requests.count { "marketvalue" in it })
        assertEquals("one page per manager", 6, fake.requests.count { it.endsWith("/transfer") })
    }

    @Test fun listingsThatNobodyBoughtLowerThePrice() = runBlocking {
        val files = MemoryFiles()
        val snapshot = load()
        val before = fake.reader(api, files).read(snapshot).model!!.chance(10_100_000, 10_000_000, 0.0)
        // Two days later all of today's listings have ended, and no transfer list mentions them.
        val later = Clock.offset(CAPTURED_AT, Duration.ofDays(2))
        val after = app.kickscout.data.HistoryReader(api, files, later).read(snapshot).model!!.chance(10_100_000, 10_000_000, 0.0)
        assertTrue("$before $after", after > before)
    }

    @Test fun aMissingManagerIsNotMistakenForNoBids() {
        fake.broken = Regex("managers/3/")
        val snapshot = load()
        assertThrows(IOException::class.java) { runBlocking { fake.reader(api).read(snapshot) } }
    }

    @Test fun bestElevenIsLegalAndLeavesTheInjuredOut() {
        val eleven = load().eleven!!
        assertEquals(11, eleven.picks.map { it.player.id }.toSet().size)
        assertEquals(1, eleven.picks.count { it.player.position == 1 })
        assertEquals(eleven.formation, (2..4).joinToString("-") { p -> "${eleven.picks.count { it.player.position == p }}" })
        assertEquals(null, BestEleven.of(emptyList()))
    }

    @Test fun playerPageHasEverything() = runBlocking {
        val page = scout.page(load(), "${fake.market[1].id}")
        assertEquals(7, page.profile!!.shirtNumber)
        assertEquals(365, page.values.size)
        assertEquals(24, page.seasons.single().matches.count { it.matchStatus == 2 })
        assertEquals(2, page.transfers.size)
        assertEquals("FCB", page.clubs["2"])
    }
}

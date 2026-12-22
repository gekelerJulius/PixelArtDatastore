package app.kickscout

import app.kickscout.score.Factor
import app.kickscout.score.Fixture
import app.kickscout.score.PlayedMatch
import app.kickscout.score.PlayerFacts
import app.kickscout.score.PriceCurve
import app.kickscout.score.Role
import app.kickscout.score.Scorer
import app.kickscout.score.TeamForm
import app.kickscout.score.TeamStrength
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScoringTest {
    private fun matches(starts: Int, bench: Int = 0, points: Int = 100) =
        List(bench) { PlayedMatch(it + 1, Role.BENCH, 0, 0) } +
            List(starts) { PlayedMatch(bench + it + 1, Role.START, 90, points) }

    private val base = PlayerFacts(
        "1", "Test", "a", "AAA", 3, 0, null, 10_000_000, 100, 2000, 0, 0, 1, matches(20),
    )
    // Points rise with the price, with some scatter around the line.
    private val pool = (1..60).map {
        base.copy(id = "p$it", marketValue = it * 700_000L, averagePoints = 40 + 2 * it + (it % 5 - 2) * 8)
    }
    private val teams = listOf(
        TeamForm("top", 55, 20, 40, 500_000_000), TeamForm("mid", 27, 20, 0, 150_000_000),
        TeamForm("low", 10, 20, -30, 60_000_000),
    )
    private val strength = TeamStrength(teams)
    private val scorer = Scorer(PriceCurve(pool), strength)
    private fun run(opponent: String, home: Boolean = true) = List(5) { Fixture(it + 1, opponent, opponent, home) }
    private fun score(p: PlayerFacts, price: Long = p.marketValue, vs: String = "mid") = scorer.score(p, price, run(vs))

    @Test fun everyFactorPullsItsOwnWay() {
        val normal = score(base).total
        assertTrue("points", score(base.copy(averagePoints = 150)).total > normal)
        assertTrue("cheaper", score(base, price = 5_000_000).total > normal)
        assertTrue("overpriced", score(base, price = 20_000_000).total < normal)
        assertTrue("easy run", score(base, vs = "low").total > normal)
        assertTrue("hard run", score(base, vs = "top").total < normal)
        assertTrue("bench", score(base.copy(history = matches(5, 15).reversed())).total < normal)
        assertTrue("rising", score(base.copy(weekChange = 800_000)).total > normal)
        assertTrue("falling", score(base.copy(weekChange = -800_000)).total < normal)
        assertTrue("doubt", score(base.copy(probability = 4)).total < normal)
        assertTrue("injured", score(base.copy(status = 1)).total < normal * 0.6)
        assertEquals(0, score(base.copy(status = 128)).total)
    }

    @Test fun weightsAddUpAndSellMirrorsBuy() {
        assertEquals(1.0, Factor.entries.sumOf { it.weight }, 1e-9)
        assertEquals(100, score(base).let { it.total + it.sell })
    }

    @Test fun cheapBenchPlayerIsNoBargain() {
        val bench = base.copy(marketValue = 1_000_000, averagePoints = 90, probability = 4, history = matches(1, 19).reversed())
        assertTrue(score(bench).total < 40)
    }

    @Test fun oneGoodCameoIsNotAnAverage() {
        val cameo = base.copy(averagePoints = 200, totalPoints = 200, history = matches(1, points = 200))
        val proven = base.copy(averagePoints = 200, totalPoints = 4000, history = matches(20, points = 200))
        fun points(p: PlayerFacts) = score(p).factors.first { it.factor == Factor.POINTS }.value
        assertTrue(points(cameo) < points(proven))
    }

    @Test fun awayIsHarderThanHome() {
        assertTrue(strength.rate(run("mid", home = false)[0]).difficulty > strength.rate(run("mid")[0]).difficulty)
    }

    @Test fun combinedStatusFlagsUseTheWorst() {
        assertEquals(score(base.copy(status = 1)).total, score(base.copy(status = 1 or 32)).total)
    }

    @Test fun missingDataLeavesTheFactorOut() {
        val bare = base.copy(history = null, probability = null, weekChange = null, dayChange = null)
        val card = scorer.score(bare, bare.marketValue, emptyList())
        assertEquals(listOf(Factor.POINTS, Factor.VALUE), card.factors.map { it.factor })
        assertTrue(card.estimated)
        assertNull(card.availabilityReason)
    }

    @Test fun firstDayOfTheSeasonDoesNotDivideByZero() {
        val fresh = pool.map { it.copy(averagePoints = 0, totalPoints = 0, history = emptyList()) }
        val start = Scorer(PriceCurve(fresh), TeamStrength(teams.map { it.copy(points = 0, matches = 0, goalDifference = 0) }))
        assertTrue(start.score(fresh[0], 10_000_000, run("mid")).total in 1..99)
    }
}

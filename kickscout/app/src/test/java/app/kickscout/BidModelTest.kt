package app.kickscout

import app.kickscout.score.Auction
import app.kickscout.score.BidLimits
import app.kickscout.score.BidModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random
import kotlin.random.asJavaRandom

/**
 * Leagues in which the true chance is known. The managers bid in a way the model does not assume
 * (each decides whether to bid at all, some round up, one always overpays), so agreement is earned.
 */
class BidModelTest {
    private class League(seed: Int, val trendMatters: Boolean) {
        val random = Random(seed)
        val gauss = random.asJavaRandom()
        fun player() = Pair(exp(random.nextDouble(ln(1e6), ln(4e7))).toLong(), gauss.nextGaussian() * 6)

        /** The best of six rivals' bids, or null when nobody is interested. */
        fun bestRival(value: Long, growth: Double): Long? = (0 until 6).mapNotNull { manager ->
            if (random.nextDouble() > 0.35) return@mapNotNull null
            val keen = if (manager == 0) 0.12 else 0.04
            val hype = if (trendMatters) 0.012 * growth.coerceIn(-8.0, 12.0) else 0.0
            val ratio = 1 + (keen * exp(gauss.nextGaussian() * 0.7) + hype).coerceAtLeast(0.0)
            val bid = (value * ratio).toLong()
            if (random.nextBoolean()) (bid / 100_000 + 1) * 100_000 else bid
        }.maxOrNull()

        fun history(n: Int, unsoldSeen: Boolean = false): List<Auction> = buildList {
            var day = 0L
            while (count { it.rivalBidKnown } < n) {
                val (value, growth) = player()
                val rival = bestRival(value, growth)
                val mine = if (random.nextDouble() < 0.2) (value * random.nextDouble(1.0, 1.25)).toLong() else null
                day++
                when {
                    mine != null && mine > (rival ?: 0) -> add(Auction(day, value, growth, mine, true))
                    rival != null -> add(Auction(day, value, growth, rival, false))
                    unsoldSeen -> add(Auction(day, value, growth, null, false))
                }
            }
        }
    }

    /** Share of new auctions that bids at the model's price for [chance] win. */
    private fun realised(league: League, model: BidModel, chance: Double, onlyContested: Boolean): Double {
        var won = 0
        var all = 0
        while (all < 1500) {
            val (value, growth) = league.player()
            val rival = league.bestRival(value, growth)
            if (rival == null && onlyContested) continue
            val bid = model.priceFor(chance, value, growth) ?: BidLimits.highest(value)
            all++
            if (bid > (rival ?: 0)) won++
        }
        return won / 1500.0
    }

    private fun study(n: Int, trend: Boolean, unsold: Boolean): Map<Double, List<Double>> = listOf(0.5, 0.8, 0.9).associateWith { chance ->
        (1..8).map { seed ->
            val league = League(seed, trend)
            realised(league, BidModel.fit(league.history(n, unsold))!!, chance, onlyContested = !unsold)
        }
    }

    @Test fun promisedChancesComeTrue() {
        for ((n, tolerance) in listOf(30 to 0.12, 150 to 0.08)) for (trend in listOf(false, true)) for (unsold in listOf(false, true)) {
            val result = study(n, trend, unsold)
            result.forEach { (chance, shares) ->
                println("n=$n trend=$trend unsold=$unsold promised $chance won %.2f (%.2f to %.2f)".format(shares.average(), shares.min(), shares.max()))
            }
            result.forEach { (chance, shares) -> assertTrue("$n $trend $unsold $chance $shares", abs(shares.average() - chance) < tolerance) }
        }
    }

    @Test fun theTrendIsUsedWhenItMatters() {
        val model = BidModel.fit(League(3, true).history(200))!!
        assertTrue(model.priceFor(0.8, 10_000_000, 10.0)!! > model.priceFor(0.8, 10_000_000, -6.0)!! + 300_000)
    }

    @Test fun moreMoneyNeverHurtsAndLimitsHold() {
        val model = BidModel.fit(League(1, true).history(60))!!
        val chances = (90..180).map { model.chance(5_000_000L * it / 100, 5_000_000, 2.0) }
        assertEquals(chances.sorted(), chances)
        val price = model.priceFor(0.8, 5_000_000, 2.0)!!
        assertTrue(price in BidLimits.lowest(5_000_000)..BidLimits.highest(5_000_000) && price % 1000 == 0L)
        assertTrue(model.chance(price, 5_000_000, 2.0) >= 0.8)
        assertNotNull(model.replay)
    }

    @Test fun tooLittleHistoryGivesNoNumber() {
        assertNull(BidModel.fit(emptyList()))
        assertNull(BidModel.fit(League(1, false).history(14)))
    }

    @Test fun myOwnWinsCountAsUpperBoundsOnly() {
        val base = League(5, false).history(60).filter { !it.mine }
        val generous = base + List(40) { Auction(it.toLong(), 10_000_000, 0.0, 16_000_000, true) }
        fun price(a: List<Auction>) = BidModel.fit(a)!!.priceFor(0.8, 10_000_000, 0.0)!!
        assertTrue("overpaying myself must not teach that it is needed", price(generous) <= price(base) + 100_000)
    }
}

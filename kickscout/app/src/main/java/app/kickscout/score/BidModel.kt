package app.kickscout.score

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * One finished Kickbase auction, seen as evidence about the best bid somebody else made.
 *
 * Kickbase's bids are sealed and the highest wins, so [price] is that best rival bid exactly when
 * another manager won. When the user won it was somewhere below [price], and when nobody bought the
 * player there was no valid bid at all ([price] is null).
 */
data class Auction(
    val day: Long, val marketValue: Long, val weekGrowth: Double, val price: Long?, val mine: Boolean,
) {
    val rivalBidKnown get() = price != null && !mine
}

/** How often bids at the model's 50% and 80% price would have won auctions it had not seen. */
data class Replay(val auctions: Int, val wonAt50: Int, val wonAt80: Int)

/**
 * The chance that a bid wins: a censored log-logistic regression on the price relative to the market
 * value, with the player's value and 7-day trend as inputs. Four numbers, because a league produces
 * tens to a few hundred auctions a year. Written out here because the alternative is pulling a
 * statistics library of several MB into the app for one four-parameter fit.
 */
class BidModel private constructor(
    private val fits: List<Fit>, private val scaling: Scaling, val replay: Replay?, val auctions: Int,
) {
    fun chance(price: Long, marketValue: Long, weekGrowth: Double): Double {
        val x = scaling.inputs(marketValue, weekGrowth)
        val y = premium(price, marketValue)
        // Averaged over refits on resampled auctions: with little data they disagree, and the
        // average is then rightly less sure of itself than any single fit.
        return fits.map { it.below(y, x) }.average()
    }

    /** The lowest allowed bid, in full thousands, with at least this chance; null if even the highest has less. */
    fun priceFor(chance: Double, marketValue: Long, weekGrowth: Double): Long? {
        var low = (BidLimits.lowest(marketValue) + 999) / 1000
        var high = BidLimits.highest(marketValue) / 1000
        if (high < low || chance(high * 1000, marketValue, weekGrowth) < chance) return null
        while (low < high) {
            val middle = (low + high) / 2
            if (chance(middle * 1000, marketValue, weekGrowth) >= chance) high = middle else low = middle + 1
        }
        return low * 1000
    }

    companion object {
        /** Below this a percentage would be made up. */
        const val ENOUGH = 15
        private const val HALF_LIFE_DAYS = 180.0

        fun fit(history: List<Auction>): BidModel? {
            val auctions = history.sortedBy { it.day }
            if (auctions.count { it.rivalBidKnown } < ENOUGH) return null
            // Do the inputs help in this league? Whichever version predicted later auctions better.
            val plain = replay(auctions, inputs = false)
            val full = replay(auctions, inputs = true)
            val inputs = full != null && plain != null && full.second > plain.second
            val scaling = Scaling(auctions, inputs)
            val random = Random(1)
            val fits = List(15) { round ->
                Fit.of(if (round == 0) auctions else List(auctions.size) { auctions[random.nextInt(auctions.size)] }, scaling)
            }
            return BidModel(fits, scaling, (if (inputs) full else plain)?.first, auctions.count { it.rivalBidKnown })
        }

        /** Fits on the past, predicts what came next, four times over; also returns the mean log-likelihood. */
        private fun replay(auctions: List<Auction>, inputs: Boolean): Pair<Replay, Double>? {
            val start = auctions.size * 6 / 10
            val tested = mutableListOf<Triple<Double, Boolean, Boolean>>()
            for (block in 0 until 4) {
                val from = start + (auctions.size - start) * block / 4
                val to = start + (auctions.size - start) * (block + 1) / 4
                val past = auctions.subList(0, from)
                if (past.count { it.rivalBidKnown } < ENOUGH) continue
                val scaling = Scaling(past, inputs)
                val fit = Fit.of(past, scaling)
                val model = BidModel(listOf(fit), scaling, null, 0)
                auctions.subList(from, to).filter { it.rivalBidKnown }.forEach {
                    fun wins(chance: Double) =
                        (model.priceFor(chance, it.marketValue, it.weekGrowth) ?: BidLimits.highest(it.marketValue)) >= it.price!!
                    val x = scaling.inputs(it.marketValue, it.weekGrowth)
                    tested += Triple(fit.logDensity(premium(it.price!!, it.marketValue), x), wins(0.5), wins(0.8))
                }
            }
            if (tested.size < 8) return null
            return Replay(tested.size, tested.count { it.second }, tested.count { it.third }) to tested.map { it.first }.average()
        }

        /** ln(price / value) with the origin moved: overbids crowd just above the value and have a long tail. */
        private fun premium(price: Long, marketValue: Long) =
            ln(max(price.toDouble() / max(marketValue, 1), ORIGIN + 0.01) - ORIGIN)
        private const val ORIGIN = 0.88
        /** Kickbase takes bids down to about 6% below the value, so an unsold player had none above that. */
        private const val NO_BID = 0.94
    }

    private class Scaling(auctions: List<Auction>, private val use: Boolean) {
        private val value = auctions.map { ln(max(it.marketValue, 1L).toDouble()) }.meanAndSpread()
        private val growth = auctions.map { it.weekGrowth }.meanAndSpread()

        fun inputs(marketValue: Long, weekGrowth: Double): DoubleArray = if (!use) doubleArrayOf(0.0, 0.0) else doubleArrayOf(
            // Capped: a player unlike anyone sold before must not be extrapolated to absurd prices.
            ((ln(max(marketValue, 1L).toDouble()) - value.first) / value.second).coerceIn(-2.5, 2.5),
            ((weekGrowth - growth.first) / growth.second).coerceIn(-2.5, 2.5),
        )

        private fun List<Double>.meanAndSpread(): Pair<Double, Double> {
            val mean = average()
            return mean to max(sqrt(sumOf { (it - mean) * (it - mean) } / size), 1e-6)
        }
    }

    private class Fit(private val p: DoubleArray) {
        private fun z(y: Double, x: DoubleArray) = (y - p[0] - p[1] * x[0] - p[2] * x[1]) / exp(p[3])
        /** P(best rival bid < y). */
        fun below(y: Double, x: DoubleArray) = 1 / (1 + exp(-z(y, x)))
        fun logDensity(y: Double, x: DoubleArray) = below(y, x).coerceIn(1e-9, 1 - 1e-9).let { ln(it) + ln(1 - it) - p[3] }

        companion object {
            /** Maximum a posteriori by Adam; the priors only matter while there are few auctions. */
            fun of(auctions: List<Auction>, scaling: Scaling): Fit {
                val newest = auctions.maxOf { it.day }
                val x = auctions.map { scaling.inputs(it.marketValue, it.weekGrowth) }
                val y = auctions.map { premium(it.price ?: (it.marketValue * NO_BID).toLong(), it.marketValue) }
                val weight = auctions.map { 0.5.pow((newest - it.day) / HALF_LIFE_DAYS) }
                val total = weight.sum()
                val p = doubleArrayOf(ln(0.17), 0.0, 0.0, ln(0.4))
                val prior = p.copyOf()
                val precision = doubleArrayOf(1.0, 10.0, 10.0, 4.0)
                val m = DoubleArray(4)
                val v = DoubleArray(4)
                for (step in 1..STEPS) {
                    val g = DoubleArray(4) { -precision[it] * (p[it] - prior[it]) }
                    val scale = exp(p[3])
                    for (i in auctions.indices) {
                        val z = (y[i] - p[0] - p[1] * x[i][0] - p[2] * x[i][1]) / scale
                        val below = 1 / (1 + exp(-z))
                        // d log-likelihood / dz: the density where the bid is known, the tail below it elsewhere.
                        val dz = if (auctions[i].rivalBidKnown) 1 - 2 * below else 1 - below
                        g[0] -= weight[i] * dz / scale
                        g[1] -= weight[i] * dz * x[i][0] / scale
                        g[2] -= weight[i] * dz * x[i][1] / scale
                        g[3] -= weight[i] * (z * dz + if (auctions[i].rivalBidKnown) 1.0 else 0.0)
                    }
                    val rate = 0.05 * (1 - step / (STEPS + 1.0))
                    for (k in 0 until 4) {
                        val slope = g[k] / total
                        m[k] = 0.9 * m[k] + 0.1 * slope
                        v[k] = 0.99 * v[k] + 0.01 * slope * slope
                        p[k] += rate * (m[k] / (1 - 0.9.pow(step))) / (sqrt(v[k] / (1 - 0.99.pow(step))) + 1e-9)
                    }
                }
                return Fit(p)
            }
            private const val STEPS = 400
        }
    }
}

/** What Kickbase's own client lets a user enter. The server may be stricter at the low end. */
object BidLimits {
    fun lowest(marketValue: Long) = Math.round(marketValue * 0.9)
    fun highest(marketValue: Long) = min(marketValue * 8, marketValue + 10_000_000)
}

/** Weekly growth in percent, the form both the model and the score use. */
fun growth(change: Long?, marketValue: Long): Double =
    change?.let { it * 100.0 / max(marketValue - it, PriceCurve.FLOOR) } ?: 0.0

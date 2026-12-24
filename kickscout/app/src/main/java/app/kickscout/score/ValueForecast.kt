package app.kickscout.score

import kotlinx.serialization.Serializable
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max

/** Expected change of a market value in percent, and the range it stays in four times out of five. */
data class Forecast(val change: Double, val low: Double, val high: Double)

@Serializable
data class ValueReport(
    val days: Int, val players: Int,
    /** Typical miss in percentage points on days the model had not seen, and of the best simple rule on the same days. */
    val error: Double, val simpleError: Double, val simpleRule: String,
    /** How much smaller the miss is, in percentage points. */
    val gain: Gain,
    private val coefficients: List<Double>, private val lowSpread: Double, private val highSpread: Double,
) {
    val adopted get() = gain.low > 0

    fun forecast(input: DoubleArray): Forecast {
        val change = predict(coefficients.toDoubleArray(), input)
        val spread = ValueModel.spread(input)
        return Forecast(change, change + lowSpread * spread, change + highSpread * spread)
    }

    companion object {
        internal fun predict(b: DoubleArray, x: DoubleArray) = x.indices.sumOf { b[it] * x[it] } + b.last()
    }
}

/**
 * Where a market value goes over the next [HORIZON] evenings: a linear model on the recent daily
 * changes, the value itself, the average points and the last match. Compared with the best of three
 * rules anyone can apply in their head, on the most recent 30% of the days.
 */
object ValueModel {
    const val HORIZON = 3
    const val DAYS_NEEDED = 15
    private const val INPUTS = 9

    /** [values] daily and oldest first, ending today; null when the player sits at the floor price or has too little history. */
    fun input(values: List<Long>, average: Double, last: PlayedMatch?, today: Int): DoubleArray? {
        if (values.size < DAYS_NEEDED) return null
        val v = values.takeLast(DAYS_NEEDED)
        if (v.any { it <= 0 } || v.last() <= PriceCurve.FLOOR) return null
        val change = List(14) { percent(v[13 - it], v[14 - it]) } // Newest first.
        // A match moves the value for a few evenings, then the daily changes have it already.
        val recent = last?.takeIf { today - it.date in 0..2 }
        return doubleArrayOf(
            change[0], change[1], change[2], change.subList(3, 7).average(), change.subList(7, 14).average(),
            ln(v.last() / 1e7), average / 100,
            recent?.takeIf { it.minutes > 0 }?.let { ((it.points - average) / 50).coerceIn(-3.0, 3.0) } ?: 0.0,
            if (recent != null && recent.minutes == 0) 1.0 else 0.0,
        )
    }

    /** A value that has been moving a lot can also miss by a lot. */
    internal fun spread(x: DoubleArray) = 0.3 + (abs(x[0]) + abs(x[1]) + abs(x[2]) + 4 * abs(x[3])) / 7

    private val RULES = listOf<Pair<String, (DoubleArray) -> Double>>(
        "nothing changes" to { 0.0 },
        "yesterday's change goes on" to { it[0] * HORIZON },
        "the past week's pace goes on" to { (it[0] + it[1] + it[2] + 4 * it[3]) / 7 * HORIZON },
    )

    private class Sample(val day: Int, val input: DoubleArray, val change: Double)

    fun learn(players: List<PastPlayer>): ValueReport? {
        val samples = players.flatMap(::samples)
        val days = samples.map { it.day }.distinct().sorted()
        if (days.size < 100 || samples.size < 3000) return null
        val split = days[days.size * 7 / 10]
        // The last training changes must be over before the first tested day begins.
        val before = samples.filter { it.day + HORIZON <= split }
        val after = samples.filter { it.day > split }
        val rule = RULES.minBy { (_, rule) -> before.sumOf { abs(it.change - rule(it.input)) } }
        val b = fit(before)
        val misses = after.groupBy { it.day }.map { (day, list) ->
            Triple(day, list.map { abs(it.change - ValueReport.predict(b, it.input)) }.average(), list.map { abs(it.change - rule.second(it.input)) }.average())
        }
        // Neighbouring days overlap and a matchday moves everyone at once, so a week counts as one observation.
        val gain = Gain.of(misses.groupBy { (it.first - split) / 7 }.values.map { week -> week.map { it.third - it.second }.average() }) ?: return null
        val residuals = after.map { (it.change - ValueReport.predict(b, it.input)) / spread(it.input) }.sorted()
        return ValueReport(
            days.size, players.size, misses.map { it.second }.average(), misses.map { it.third }.average(), rule.first, gain,
            fit(samples).toList(), residuals[residuals.size / 10], residuals[residuals.size * 9 / 10],
        )
    }

    private fun fit(samples: List<Sample>): DoubleArray {
        val regression = Regression(INPUTS)
        samples.forEach { regression.add(it.input, it.change) }
        return regression.solve(0.001)
    }

    private fun samples(player: PastPlayer): List<Sample> {
        val matches = player.matches.sortedBy { it.date }
        return (DAYS_NEEDED - 1 until player.values.size - HORIZON).mapNotNull { i ->
            val today = player.firstDay + i
            val past = matches.takeWhile { it.date <= today }
            val season = past.filter { it.season == past.last().season }
            val played = season.filter { it.minutes > 0 }
            val average = if (played.isEmpty()) 0.0 else played.map { it.points }.average()
            val last = past.lastOrNull()?.let { PlayedMatch(it.day, it.role, it.minutes, it.points, it.date) }
            val input = input(player.values.subList(i + 1 - DAYS_NEEDED, i + 1), average, last, today) ?: return@mapNotNull null
            Sample(today, input, percent(player.values[i], player.values[i + HORIZON], 30.0))
        }
    }

    private fun percent(from: Long, to: Long, limit: Double = 10.0) = ((to - from) * 100.0 / max(from, 1)).coerceIn(-limit, limit)
}

package app.kickscout.score

import kotlinx.serialization.Serializable
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/** One match of the past two seasons as the player's performance page lists it. */
@Serializable
data class PastMatch(
    val season: String, val day: Int, /** Epoch day. */ val date: Int, val role: Role, val minutes: Int, val points: Int,
    val team: String, val opponent: String, val home: Boolean, val scored: Int, val conceded: Int,
)

/** What is known about a player's past: matches oldest first, and one market value a day from [firstDay] on. */
@Serializable
class PastPlayer(val id: String, val position: Int, val matches: List<PastMatch>, val firstDay: Int, val values: List<Long>) {
    fun value(day: Int): Long = values.getOrElse(day - firstDay) { 0 }
}

/**
 * Least squares with a penalty that pulls towards [prior]; with [positive], no coefficient below zero.
 * Coordinate descent on the normal equations, written here because it is a dozen lines and the
 * alternative is a linear algebra library for two problems of at most ten unknowns.
 */
internal class Regression(private val size: Int) {
    private val xx = Array(size) { DoubleArray(size) }
    private val xy = DoubleArray(size)
    private val mx = DoubleArray(size)
    private var my = 0.0
    private var n = 0.0

    fun add(x: DoubleArray, y: Double) {
        for (i in 0 until size) {
            for (j in 0..i) xx[i][j] += x[i] * x[j]
            xy[i] += x[i] * y
            mx[i] += x[i]
        }
        my += y
        n++
    }

    /** The coefficients, and the intercept last. */
    fun solve(penalty: Double, prior: DoubleArray = DoubleArray(size), positive: Boolean = false): DoubleArray {
        val b = prior.copyOf()
        if (n < 2) return b + 0.0
        fun cov(i: Int, j: Int) = xx[max(i, j)][minOf(i, j)] / n - mx[i] / n * mx[j] / n
        repeat(500) {
            var moved = 0.0
            for (i in 0 until size) {
                val variance = cov(i, i)
                // Relative to the input's own variance, so that the unit of an input does not matter.
                val ridge = penalty * variance + 1e-9
                var rest = xy[i] / n - mx[i] / n * my / n
                for (j in 0 until size) if (j != i) rest -= cov(i, j) * b[j]
                var next = (rest + ridge * prior[i]) / (variance + ridge)
                if (positive) next = max(next, 0.0)
                moved = max(moved, abs(next - b[i]))
                b[i] = next
            }
            if (moved < 1e-9) return@repeat
        }
        return b + (my / n - b.indices.sumOf { b[it] * mx[it] / n })
    }
}

/** Mean and a 90% interval of it, from differences between blocks of time that are taken as independent. */
@Serializable
data class Gain(val mean: Double, val low: Double, val high: Double) {
    companion object {
        /** Two-sided 90% points of Student's t for 1, 2, 3 ... degrees of freedom. */
        private val T = doubleArrayOf(6.31, 2.92, 2.35, 2.13, 2.02, 1.94, 1.89, 1.86, 1.83, 1.81, 1.80, 1.78, 1.77, 1.76, 1.75)

        fun of(blocks: List<Double>): Gain? {
            if (blocks.size < 3) return null
            val mean = blocks.average()
            val error = sqrt(blocks.sumOf { (it - mean) * (it - mean) } / (blocks.size - 1) / blocks.size)
            val margin = error * (T.getOrNull(blocks.size - 2) ?: 1.70)
            return Gain(mean, mean - margin, mean + margin)
        }
    }
}

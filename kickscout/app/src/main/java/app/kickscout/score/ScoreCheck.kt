package app.kickscout.score

import kotlinx.serialization.Serializable
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** How good a ranking of the players was, averaged over matchdays. */
@Serializable
data class Quality(
    /** Rank correlation with what came: 0 is guessing, 1 is perfect. */
    val agreement: Double,
    /** Points per match over the next five matches of the twenty players ranked highest. */
    val topPoints: Double,
    /** The same, minus what players at their price normally score. */
    val topExtra: Double,
)

@Serializable
data class ScoreReport(
    val matchdays: Int, val players: Int,
    val current: Quality, val learned: Quality,
    /** Ranking by average points alone: what the score has to beat to be worth its complexity. */
    val average: Quality,
    /** Points per match of everyone, for comparison. */
    val everyone: Double,
    /** Agreement of the learned weights minus agreement of the current ones, on matchdays they were not fitted to. */
    val gain: Gain,
    val weights: Map<Factor, Double>,
) {
    /** Only when the weights are better beyond doubt; otherwise a lucky fit would replace a sane default. */
    val adopted get() = gain.low > 0
}

/**
 * Rebuilds the score as it would have been before every past matchday and compares it with the five
 * matches that followed.
 *
 * What it cannot see: Kickbase's line-up forecast and injury status of that day, which nobody
 * archives, and players who have left the league since. So this checks the six factors, not the
 * injury discount.
 */
object ScoreCheck {
    private class Sample(val factors: DoubleArray, val target: Double, val average: Int, val points: Double, val extra: Double)
    private class Round(val index: Int, val samples: List<Sample>)

    fun run(players: List<PastPlayer>): ScoreReport? {
        val rounds = rounds(players)
        // Targets of neighbouring matchdays share matches, so whole blocks are left out of the fit
        // together with the matchdays whose five matches reach into them.
        val blocks = rounds.chunked(WINDOW).let { if (it.size > 1 && it.last().size < 3) it.dropLast(2) + listOf(it[it.size - 2] + it.last()) else it }
        if (blocks.size < 4) return null
        val now = weights { it.weight }
        val results = blocks.map { block ->
            val apart = rounds.filter { it.index <= block.first().index - WINDOW || it.index >= block.last().index + WINDOW }
            val fitted = fit(apart)
            block.map { round -> listOf(now, fitted).map { quality(round) { s -> total(s, it) } } + quality(round) { it.average.toDouble() } }
        }
        val gain = Gain.of(results.map { block -> block.map { it[1].agreement - it[0].agreement }.average() }) ?: return null
        val all = results.flatten()
        fun mean(which: Int) = all.map { it[which] }.let { q ->
            Quality(q.map { it.agreement }.average(), q.map { it.topPoints }.average(), q.map { it.topExtra }.average())
        }
        val final = fit(rounds)
        return ScoreReport(
            rounds.size, rounds.maxOf { it.samples.size }, mean(0), mean(1), mean(2),
            rounds.map { r -> r.samples.map { it.points }.average() }.average(), gain,
            Factor.entries.associateWith { final[it.ordinal] },
        )
    }

    private fun rounds(players: List<PastPlayer>): List<Round> {
        val matches = players.associateWith { p -> p.matches.groupBy { it.season } }
        val days = players.flatMap { p -> p.matches.map { it.season to it.day } }.groupingBy { it }.eachCount()
            .filterValues { it > 20 }.keys.sortedWith(compareBy({ it.first }, { it.second }))
        // Every player's list holds his club's results; together they give the table of any day.
        val results = players.flatMap { it.matches }.associateBy { Triple(it.season, it.day, it.team) }.values.groupBy { it.season }
        return days.mapIndexedNotNull { index, (season, day) ->
            val start = results.getValue(season).filter { it.day == day }.minOf { it.date }
            val facts = players.mapNotNull { player ->
                val season0 = matches.getValue(player)[season].orEmpty()
                // By date: a postponed match is played after matchdays with a higher number.
                val before = season0.filter { it.date < start }
                val value = player.value(start - 1)
                if (value <= PriceCurve.FLOOR || before.isEmpty()) return@mapNotNull null
                val after = season0.filter { it.date >= start }.sortedBy { it.date }.take(WINDOW)
                if (after.size < 3) return@mapNotNull null
                val played = before.filter { it.minutes > 0 }
                val week = player.value(start - 8)
                val yesterday = player.value(start - 2)
                PlayerFacts(
                    player.id, "", after[0].team, "", player.position, 0, null, value,
                    if (played.isEmpty()) 0 else played.map { it.points }.average().roundToInt(), null,
                    if (week > 0) value - week else null, if (yesterday > 0) value - yesterday else null,
                    history = before.sortedBy { it.date }.map { PlayedMatch(it.day, it.role, it.minutes, it.points, it.date) },
                ) to after
            }
            if (facts.size < 60) return@mapIndexedNotNull null
            val worth = facts.groupBy({ it.first.teamId }, { it.first.marketValue }).mapValues { it.value.sum() }
            val table = results.getValue(season).filter { it.date < start }.groupBy { it.team }.map { (team, list) ->
                TeamForm(
                    team, list.sumOf { if (it.scored > it.conceded) 3L else if (it.scored == it.conceded) 1L else 0L }.toInt(), list.size,
                    list.sumOf { it.scored - it.conceded }, worth[team] ?: 0,
                )
            }
            val curve = PriceCurve(facts.map { it.first })
            val scorer = Scorer(curve, TeamStrength(table))
            Round(index, facts.map { (player, after) ->
                val card = scorer.score(player, player.marketValue, after.map { Fixture(it.day, it.opponent, it.opponent, it.home) })
                val known = card.factors.associate { it.factor to it.value * card.availability }
                val rest = known.values.average()
                val points = after.map { it.points }.average()
                Sample(
                    DoubleArray(Factor.entries.size) { known[Factor.entries[it]] ?: rest },
                    // The two things a purchase is for: many points, and more of them than the price buys elsewhere.
                    (curve.pointsScore(points) + curve.valueScore(points, player.marketValue)) / 2,
                    player.averagePoints, points, points - curve.expected(player.marketValue),
                )
            })
        }
    }

    /** Weights that add up to one. Pulled towards the current ones, so that little data changes little. */
    private fun fit(rounds: List<Round>): DoubleArray {
        val now = weights { it.weight }
        val scale = Regression(1)
        val all = Regression(now.size)
        for (round in rounds) for (sample in round.samples) {
            scale.add(doubleArrayOf(total(sample, now)), sample.target)
            all.add(sample.factors, sample.target)
        }
        val slope = scale.solve(0.0)[0].coerceAtLeast(0.05)
        val found = all.solve(PULL, DoubleArray(now.size) { now[it] * slope }, positive = true).copyOf(now.size)
        val sum = found.sum()
        return if (sum > 1e-6) DoubleArray(now.size) { found[it] / sum } else now
    }

    private fun quality(round: Round, rank: (Sample) -> Double): Quality {
        val samples = round.samples
        val scores = samples.map(rank)
        val top = samples.indices.sortedByDescending { scores[it] }.take(20).map { samples[it] }
        return Quality(
            correlation(ranks(scores), ranks(samples.map { it.target })), top.map { it.points }.average(), top.map { it.extra }.average(),
        )
    }

    private fun weights(of: (Factor) -> Double) = DoubleArray(Factor.entries.size) { of(Factor.entries[it]) }
    private fun total(sample: Sample, weights: DoubleArray) = weights.indices.sumOf { weights[it] * sample.factors[it] }

    private fun ranks(values: List<Double>): DoubleArray {
        val order = values.indices.sortedBy { values[it] }
        val ranks = DoubleArray(values.size)
        var i = 0
        while (i < order.size) {
            var j = i
            while (j + 1 < order.size && values[order[j + 1]] == values[order[i]]) j++
            for (k in i..j) ranks[order[k]] = (i + j) / 2.0
            i = j + 1
        }
        return ranks
    }

    private fun correlation(a: DoubleArray, b: DoubleArray): Double {
        val ma = a.average()
        val mb = b.average()
        val spread = sqrt(a.sumOf { (it - ma) * (it - ma) } * b.sumOf { (it - mb) * (it - mb) })
        return if (spread > 0) a.indices.sumOf { (a[it] - ma) * (b[it] - mb) } / spread else 0.0
    }

    private const val WINDOW = 5
    private const val PULL = 0.05
}

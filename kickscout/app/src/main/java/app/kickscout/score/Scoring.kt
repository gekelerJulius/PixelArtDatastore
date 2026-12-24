package app.kickscout.score

import kotlinx.serialization.Serializable
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/*
 * One number per player, 0 to 100: how much is he worth having at this price, right now?
 *
 * A weighted mean of six factors, then multiplied by [ScoreCard.availability]. Being injured is a
 * multiplier and not a seventh factor because it does not trade off: no fixture list makes up for
 * not playing. The sell score is 100 minus the same number, so the two lists cannot disagree.
 *
 * The weights below are judgement. [ScoreCheck] tests them against past matchdays on the user's
 * phone and replaces them if others predicted better; the other constants stay judgement.
 */

enum class Factor(val label: String, val weight: Double) {
    POINTS("Average points", 0.25),
    VALUE("Value for money", 0.25),
    STARTS("Plays reliably", 0.20),
    FIXTURES("Next 5 opponents", 0.15),
    MOMENTUM("Market trend", 0.08),
    FORM("Recent form", 0.07),
}

@Serializable
enum class Role { START, SUB, BENCH, ABSENT }

@Serializable
data class PlayedMatch(val day: Int, val role: Role, val minutes: Int, val points: Int, /** Epoch day. */ val date: Int = 0)

data class Fixture(val day: Int, val opponent: String, val opponentId: String, val home: Boolean)

/** 0 is the easiest opponent imaginable, 100 the hardest. */
data class RatedFixture(val fixture: Fixture, val difficulty: Int)

data class TeamForm(val id: String, val points: Int, val matches: Int, val goalDifference: Int, val squadValue: Long)

@Serializable
data class PlayerFacts(
    val id: String,
    val name: String,
    val teamId: String,
    val team: String,
    /** 1 goalkeeper, 2 defender, 3 midfielder, 4 forward. */
    val position: Int,
    val status: Int,
    val statusText: String? = null,
    val marketValue: Long,
    val averagePoints: Int,
    val totalPoints: Int? = null,
    val weekChange: Long? = null,
    val dayChange: Long? = null,
    /** Kickbase's own forecast for the next match: 1 certain ... 5 out, null when it has none. */
    val probability: Int? = null,
    /** This season's finished matches, oldest first; null while they have not been fetched. */
    val history: List<PlayedMatch>? = null,
    /** Path below Kickbase's image host. */
    val image: String? = null,
)

data class FactorScore(val factor: Factor, val value: Int, val reason: String, /** Share of the total. */ val weight: Double = factor.weight)

data class ScoreCard(
    val total: Int,
    val factors: List<FactorScore>,
    val availability: Double,
    val availabilityReason: String?,
    val fixtures: List<RatedFixture>,
    /** Without the match history the score leans on fewer facts. */
    val estimated: Boolean,
    /** What his points are normally worth; null while too few players have any. */
    val fairPrice: Long? = null,
) {
    val sell get() = 100 - total
}

/** Average points as a function of the price, fitted to everyone who has points this season. */
class PriceCurve(players: List<PlayerFacts>) {
    // At the 500k floor the price says "nobody wants him", not what he is worth.
    private val sample = players.filter { it.averagePoints > 0 && it.marketValue > FLOOR }
    private val meanX = sample.map { ln(it.marketValue.toDouble()) }.averageOr(0.0)
    val mean = sample.map { it.averagePoints.toDouble() }.averageOr(0.0)
    private val slope: Double
    val spread: Double
    private val residualSpread: Double

    init {
        val sxx = sample.sumOf { (ln(it.marketValue.toDouble()) - meanX).let { d -> d * d } }
        val sxy = sample.sumOf { (ln(it.marketValue.toDouble()) - meanX) * (it.averagePoints - mean) }
        slope = if (sxx > 0) sxy / sxx else 0.0
        spread = sample.map { it.averagePoints - mean }.deviation()
        residualSpread = sample.map { it.averagePoints - expected(it.marketValue) }.deviation()
    }

    /** The price at which this many points are normal, kept within the prices the curve was fitted to. */
    fun fairPrice(points: Double): Long? {
        if (sample.size < 20 || slope <= 0) return null
        val price = exp(meanX + (points - mean) / slope)
        return price.coerceIn(FLOOR.toDouble(), sample.maxOf { it.marketValue }.toDouble()).toLong()
    }

    fun expected(price: Long) = max(0.0, mean + slope * (ln(max(price, FLOOR).toDouble()) - meanX))
    fun pointsScore(points: Double) = percent((points - mean) / spread)
    fun valueScore(points: Double, price: Long) = percent((points - expected(price)) / residualSpread)

    companion object { const val FLOOR = 500_000L }
}

/** How strong each club is, as a z-score within the competition. */
class TeamStrength(teams: List<TeamForm>) {
    private val z: Map<String, Double>

    init {
        // Five average matches are mixed in, so that one 5:0 in August does not make a champion.
        val points = standardise(teams.map { (it.points + 5 * 1.35) / (it.matches + 5) })
        val goals = standardise(teams.map { it.goalDifference / (it.matches + 5.0) })
        val value = standardise(teams.map { ln(max(it.squadValue, 1_000_000L).toDouble()) })
        z = teams.indices.associate { i ->
            // The table takes over from the squad's market value as the season goes on.
            val table = teams[i].matches / (teams[i].matches + 8.0)
            teams[i].id to table * (points[i] + goals[i]) / 2 + (1 - table) * value[i]
        }
    }

    fun rate(fixture: Fixture): RatedFixture {
        val venue = if (fixture.home) -HOME_EDGE else HOME_EDGE
        return RatedFixture(fixture, percent((z[fixture.opponentId] ?: 0.0) + venue).roundToInt())
    }

    private companion object { const val HOME_EDGE = 0.35 }
}

class Scorer(
    private val curve: PriceCurve, private val strength: TeamStrength,
    /** From [ScoreCheck], once it has found better ones. */
    private val weights: Map<Factor, Double> = Factor.entries.associateWith { it.weight },
) {

    fun score(player: PlayerFacts, price: Long, upcoming: List<Fixture>): ScoreCard {
        val fixtures = upcoming.take(5).map(strength::rate)
        val points = settledAverage(player)
        val starts = starts(player)
        val factors = listOfNotNull(
            FactorScore(Factor.POINTS, curve.pointsScore(points).roundToInt(), "${player.averagePoints} per match"),
            value(points, price),
            starts,
            fixtures(fixtures),
            momentum(player),
            form(player),
        ).let { known ->
            // A factor without data is left out and its weight shared, rather than guessed at 50.
            val sum = known.sumOf { weights.getValue(it.factor) }
            known.map { it.copy(weight = if (sum > 0) weights.getValue(it.factor) / sum else 1.0 / known.size) }
        }
        val mean = factors.sumOf { it.value * it.weight }
        val (available, reason) = availability(player.status)
        // A bargain who never leaves the bench would otherwise still reach a middling score.
        val gate = if (starts == null) 1.0 else 0.5 + 0.5 * min(1.0, starts.value / 50.0)
        return ScoreCard(
            total = (mean * available * gate).roundToInt().coerceIn(0, 100),
            factors = factors, availability = available * gate,
            availabilityReason = reason ?: "Rarely plays".takeIf { gate < 0.9 },
            fixtures = fixtures, estimated = player.history == null,
            fairPrice = curve.fairPrice(points).takeIf { player.averagePoints > 0 },
        )
    }

    /** One 200-point cameo is not a 200-point average: few matches are pulled towards the price's norm. */
    private fun settledAverage(player: PlayerFacts): Double {
        val average = player.averagePoints.toDouble()
        val matches = player.history?.count { it.minutes > 0 }
            ?: player.totalPoints?.takeIf { player.averagePoints > 0 }?.let { it / player.averagePoints }
            ?: return average
        return (average * matches + curve.expected(player.marketValue) * 3) / (matches + 3)
    }

    private fun value(points: Double, price: Long): FactorScore {
        val gap = (points - curve.expected(price)).roundToInt()
        val reason = when {
            abs(gap) < 3 -> "Priced about right"
            gap > 0 -> "$gap points above players at this price"
            else -> "${-gap} points below players at this price"
        }
        return FactorScore(Factor.VALUE, curve.valueScore(points, price).roundToInt(), reason)
    }

    private fun starts(player: PlayerFacts): FactorScore? {
        val history = player.history.orEmpty()
        val recent = history.takeLast(5)
        val forecast = FORECAST[player.probability]
        val parts = listOfNotNull(
            history.takeIf { it.isNotEmpty() }?.let { 0.3 to it.map(::playingTime).average() * 100 },
            recent.takeIf { it.isNotEmpty() }?.let { 0.4 to it.map(::playingTime).average() * 100 },
            forecast?.let { 0.3 to it.first },
        )
        if (parts.isEmpty()) return null
        val reason = listOfNotNull(
            recent.takeIf { it.isNotEmpty() }
                ?.let { "Started ${it.count { m -> m.role == Role.START }} of last ${it.size}" },
            history.takeIf { it.isNotEmpty() }
                ?.let { "${it.count { m -> m.role == Role.START }} of ${it.size} this season" },
            forecast?.let { "next match: ${it.second}" },
        ).joinToString(", ")
        val value = parts.sumOf { it.first * it.second } / parts.sumOf { it.first }
        return FactorScore(Factor.STARTS, value.roundToInt(), reason)
    }

    /** A start counts in full, however early he comes off; a substitute counts for his minutes. */
    private fun playingTime(match: PlayedMatch) =
        if (match.role == Role.START) 1.0 else min(match.minutes, 90) / 90.0

    private fun fixtures(rated: List<RatedFixture>): FactorScore? {
        if (rated.isEmpty()) return null
        val weights = rated.indices.map { 1 - 0.1 * it }
        val difficulty = rated.indices.sumOf { rated[it].difficulty * weights[it] } / weights.sum()
        // Five opponents average out towards 50; 1.5 restores a spread comparable to the other factors.
        val value = (50 + (50 - difficulty) * 1.5).coerceIn(0.0, 100.0)
        val reason = when {
            value >= 65 -> "Easy run"
            value >= 50 -> "Fairly kind run"
            value >= 35 -> "Fairly tough run"
            else -> "Tough run"
        }
        return FactorScore(Factor.FIXTURES, value.roundToInt(), reason)
    }

    private fun momentum(player: PlayerFacts): FactorScore? {
        val week = player.weekChange?.let { growth(it, player.marketValue) }
        val day = player.dayChange?.let { growth(it, player.marketValue) }
        // Yesterday alone is noisy, the week alone misses a turn.
        val pace = listOfNotNull(week, day?.times(7)).averageOr(null) ?: return null
        val reason = listOfNotNull(week?.let { "${signed(it)} in 7 days" }, day?.let { "${signed(it)} last day" })
        return FactorScore(Factor.MOMENTUM, (50 + 4 * pace).coerceIn(0.0, 100.0).roundToInt(), reason.joinToString(", "))
    }

    private fun form(player: PlayerFacts): FactorScore? {
        val played = player.history.orEmpty().filter { it.minutes > 0 }.takeLast(5)
        if (played.size < 3 || player.averagePoints <= 0) return null
        val recent = played.map { it.points }.average()
        val value = 50 + 50 * (recent / player.averagePoints - 1)
        val reason = "${recent.roundToInt()} per match in his last ${played.size}"
        return FactorScore(Factor.FORM, value.coerceIn(0.0, 100.0).roundToInt(), reason)
    }

    private companion object {
        val FORECAST = mapOf(
            1 to (95.0 to "certain to start"), 2 to (80.0 to "expected to start"), 3 to (50.0 to "50/50"),
            4 to (20.0 to "unlikely to start"), 5 to (0.0 to "not playing"),
        )
    }
}

/** Kickbase's status is a set of bit flags; the most serious one counts. */
fun availability(status: Int): Pair<Double, String?> = when {
    status == 0 -> 1.0 to null
    status and 128 != 0 -> 0.0 to "Left the league"
    status and 64 != 0 -> 0.3 to "Not in the squad"
    status and 1 != 0 -> 0.45 to "Injured"
    status and 256 != 0 -> 0.5 to "Absent"
    status and 4 != 0 -> 0.6 to "Rehab training"
    status and 8 != 0 -> 0.7 to "Red card"
    status and 16 != 0 -> 0.8 to "Second yellow card"
    status and 32 != 0 -> 0.85 to "Fifth yellow card"
    status and 2 != 0 -> 0.85 to "Knock"
    else -> 1.0 to null
}

private fun signed(percent: Double) = String.format(java.util.Locale.US, "%+.1f%%", percent)

/** z-score to 0..100 along a logistic curve: average is 50, two deviations up is about 96. */
private fun percent(z: Double) = if (z.isFinite()) 100 / (1 + exp(-1.6 * z)) else 50.0

private fun standardise(values: List<Double>): List<Double> {
    val mean = values.averageOr(0.0)
    val deviation = values.map { it - mean }.deviation()
    return values.map { (it - mean) / deviation }
}

/** Never zero, so that a season without any results divides cleanly. */
private fun List<Double>.deviation() = sqrt(map { it * it }.averageOr(0.0)).let { if (it > 1e-9) it else 1.0 }

private fun List<Double>.averageOr(default: Double): Double = if (isEmpty()) default else average()
@JvmName("averageOrNull")
private fun List<Double>.averageOr(default: Nothing?): Double? = if (isEmpty()) default else average()

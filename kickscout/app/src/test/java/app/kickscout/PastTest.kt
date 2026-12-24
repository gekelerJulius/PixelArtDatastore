package app.kickscout

import app.kickscout.score.PastMatch
import app.kickscout.score.PastPlayer
import app.kickscout.score.Role
import app.kickscout.score.ScoreCheck
import app.kickscout.score.ScoreReport
import app.kickscout.score.ValueModel
import app.kickscout.score.ValueReport
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.random.Random
import kotlin.random.asJavaRandom

/** Seasons in which the truth is known. Real ones only exist behind a Kickbase login. */
class PastTest {
    /** [momentum]: how much of a day's value change carries over to the next; [opponent]: how much it matters who one plays. */
    class World(seed: Int, val momentum: Double = 0.8, val opponent: Double = 0.25, val formLasts: Boolean = false, val matchMoves: Double = 0.0) {
        val random = Random(seed)
        private val gauss = random.asJavaRandom()
        private fun noise() = gauss.nextGaussian()
        private val strength = List(18) { noise() }

        /** 2025/26 from January and 2026/27 to December: what a year of values covers. */
        fun players(count: Int = 300): List<PastPlayer> {
            val seasons = listOf(Triple("2025/2026", 20320, 34), Triple("2026/2027", 20692, 15))
            val pairs = HashMap<Triple<String, Int, Int>, Triple<Int, Int, Int>>()
            for ((season, _, days) in seasons) for (day in 1..days) {
                val order = (0 until 18).shuffled(random)
                for (k in 0 until 9) {
                    val (a, b) = order[2 * k] to order[2 * k + 1]
                    val ga = (1.4 * exp(0.3 * (strength[a] - strength[b])) + 0.6 * noise()).toInt().coerceAtLeast(0)
                    val gb = (1.2 * exp(0.3 * (strength[b] - strength[a])) + 0.6 * noise()).toInt().coerceAtLeast(0)
                    pairs[Triple(season, day, a)] = Triple(b, ga, gb)
                    pairs[Triple(season, day, b)] = Triple(a, gb, ga)
                }
            }
            return List(count) { id ->
                val team = id % 18
                val skill = random.nextDouble(20.0, 130.0)
                val starter = if (random.nextDouble() < 0.55) random.nextDouble(0.7, 0.98) else random.nextDouble(0.05, 0.5)
                var form = 0.0
                val matches = seasons.flatMap { (season, start, days) ->
                    (1..days).map { day ->
                        val (other, scored, conceded) = pairs.getValue(Triple(season, day, team))
                        form = if (formLasts) 0.9 * form + 0.35 * noise() else 0.0
                        val role = if (random.nextDouble() < starter) Role.START else if (random.nextDouble() < 0.4) Role.SUB else Role.BENCH
                        val minutes = when (role) { Role.START -> 90; Role.SUB -> 20; else -> 0 }
                        val points = if (minutes == 0) 0.0 else
                            skill * (if (role == Role.SUB) 0.4 else 1.0) * (1 - opponent * strength[other]) * exp(form) + 25 * noise()
                        PastMatch(season, day, start + 7 * day, role, minutes, points.toInt(), "$team", "$other", (day + team) % 2 == 0, scored, conceded)
                    }
                }
                val played = matches.associateBy { it.date }
                var value = (skill * starter).pow(2) * 2500 * exp(0.35 * noise()) + 600_000
                var change = 0.0
                val values = List(365) { i ->
                    val match = played[20446 + i]
                    val hit = if (match == null) 0.0 else matchMoves * ((match.points - skill * starter) / 50).coerceIn(-2.0, 2.0)
                    change = momentum * change + 0.35 * noise() + hit
                    value *= 1 + change / 100
                    value.toLong()
                }
                PastPlayer("$id", 1 + id % 4, matches, 20446, values)
            }
        }
    }

    private fun show(name: String, r: ScoreReport) = println(
        "$name: %d matchdays, agreement now %.3f learned %.3f average %.3f, gain %.3f (%.3f to %.3f) %s | top20 pts %.0f / %.0f / %.0f all %.0f | ".format(
            r.matchdays, r.current.agreement, r.learned.agreement, r.average.agreement, r.gain.mean, r.gain.low, r.gain.high,
            if (r.adopted) "ADOPTED" else "kept", r.current.topPoints, r.learned.topPoints, r.average.topPoints, r.everyone,
        ) + r.weights.entries.joinToString { "${it.key} %.2f".format(it.value) },
    )

    @Test fun theScoreCheckReadsTheWorldCorrectly() {
        val heavy = (1..5).map { ScoreCheck.run(World(it, opponent = 0.6).players())!!.also { r -> show("opponents matter $it", r) } }
        val none = (1..5).map { ScoreCheck.run(World(it, opponent = 0.0).players())!!.also { r -> show("opponents irrelevant $it", r) } }
        fun fixtures(r: List<ScoreReport>) = r.map { it.weights.getValue(app.kickscout.score.Factor.FIXTURES) }.average()
        assertTrue("${fixtures(heavy)} ${fixtures(none)}", fixtures(heavy) > fixtures(none) + 0.05)
        for (r in heavy + none) {
            assertEquals(1.0, r.weights.values.sum(), 1e-9)
            assertTrue(r.weights.values.all { it >= 0 })
            assertTrue(r.current.topPoints > r.everyone + 15)
        }
    }

    @Test fun valueForecastWinsOnlyWhereThereIsSomethingToLearn() {
        fun many(name: String, world: (Int) -> World) = (1..5).map { seed ->
            ValueModel.learn(world(seed).players(200))!!.also { println("$name $seed: error %.2f simple %.2f (%s) gain %.3f (%.3f to %.3f) %s".format(it.error, it.simpleError, it.simpleRule, it.gain.mean, it.gain.low, it.gain.high, if (it.adopted) "ADOPTED" else "kept")) }
        }
        assertTrue(many("fading trend + matches") { World(it, 0.8, matchMoves = 0.5) }.all { it.adopted })
        val walk = many("random walk") { World(it, 0.0) }
        // Where nothing can be predicted, the simple rule "nothing changes" is already the truth.
        assertTrue(walk.all { it.simpleRule == "nothing changes" && abs(it.gain.mean) < 0.02 })
        assertTrue(walk.count { it.adopted } <= 1)
    }

    @Test fun theRangeHoldsFourTimesOutOfFive() {
        val world = World(9, 0.8, matchMoves = 0.5)
        val report: ValueReport = ValueModel.learn(world.players(200))!!
        var inside = 0
        var all = 0
        for (p in World(10, 0.8, matchMoves = 0.5).players(200)) for (i in 20 until 360 step 7) {
            val x = ValueModel.input(p.values.subList(0, i + 1), 50.0, null, p.firstDay + i) ?: continue
            val f = report.forecast(x)
            val real = (p.values[i + 3] - p.values[i]) * 100.0 / p.values[i]
            all++
            if (real in f.low..f.high) inside++
        }
        println("range held ${inside * 100 / all}% of $all")
        assertEquals(0.8, inside.toDouble() / all, 0.06)
    }

    @Test fun tooLittlePastSaysNothing() {
        assertNull(ScoreCheck.run(emptyList()))
        assertNull(ScoreCheck.run(World(1).players(20)))
        assertNull(ValueModel.learn(emptyList()))
    }
}

package app.kickscout.data

import app.kickscout.score.Factor
import app.kickscout.score.Forecast
import app.kickscout.score.PastMatch
import app.kickscout.score.PastPlayer
import app.kickscout.score.PlayedMatch
import app.kickscout.score.PlayerFacts
import app.kickscout.score.PriceCurve
import app.kickscout.score.ScoreCheck
import app.kickscout.score.ScoreReport
import app.kickscout.score.ValueModel
import app.kickscout.score.ValueReport
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import java.io.IOException
import java.time.Clock
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeParseException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/** What the past said. Either part is null when there was too little of it. */
@Serializable
data class Learned(val at: Long, val score: ScoreReport?, val value: ValueReport?)

/**
 * Tests the score and the value forecast on the past of every player. That is two requests per
 * player, about a thousand, so it only runs when the user asks for it and only the result is kept.
 */
class Learner(private val api: KickbaseApi, private val store: TextStore, private val clock: Clock = Clock.systemUTC()) {
    private val json = Json { ignoreUnknownKeys = true }
    private val reports = ConcurrentHashMap<String, Learned>()
    /** Read so far in this session, so that a lost connection does not cost the first 400 players. */
    private val read = ConcurrentHashMap<String, PastPlayer>()
    private class Values(val evening: Int, val firstDay: Int, val values: List<Long>)
    private val recent = ConcurrentHashMap<String, Values>()

    fun report(competition: String): Learned? = reports[competition] ?: try {
        store.read(name(competition))?.let { json.decodeFromString(Learned.serializer(), it) }?.also { reports[competition] = it }
    } catch (_: SerializationException) {
        null // From another version of the app.
    }

    /** The weights the score should use, or null to stay with its own. */
    fun weights(competition: String): Map<Factor, Double>? = report(competition)?.score?.takeIf { it.adopted }?.weights

    suspend fun learn(snapshot: Snapshot, progress: (Int, Int) -> Unit): Learned = coroutineScope {
        val competition = snapshot.league.competitionId
        val players = snapshot.candidates.map { it.player }
        val done = AtomicInteger()
        val past = players.map { player ->
            async {
                val key = "$competition/${player.id}"
                val one = read[key] ?: try {
                    past(competition, player).also { read[key] = it }
                } catch (_: IOException) {
                    null
                }
                progress(done.incrementAndGet(), players.size)
                one
            }
        }.awaitAll().filterNotNull()
        if (past.size < players.size * 0.9) throw IOException("Kickbase did not answer for ${players.size - past.size} of ${players.size} players. Try again, the rest is kept.")
        val learned = withContext(Dispatchers.Default) { Learned(clock.millis(), ScoreCheck.run(past), ValueModel.learn(past)) }
        withContext(Dispatchers.IO) { store.write(name(competition), json.encodeToString(Learned.serializer(), learned)) }
        reports[competition] = learned
        read.clear()
        learned
    }

    /** For the market and the squad, once the model has proven itself. One request per player and evening. */
    suspend fun forecasts(snapshot: Snapshot): Map<String, Forecast> = coroutineScope {
        val competition = snapshot.league.competitionId
        val model = report(competition)?.value?.takeIf { it.adopted } ?: return@coroutineScope emptyMap()
        snapshot.candidates.filter { (it.listing != null || it.owned != null) && it.player.history != null && it.player.marketValue > PriceCurve.FLOOR }
            .map { candidate ->
                async {
                    try {
                        val v = values(competition, candidate.player.id)
                        forecast(model, v.firstDay, v.values, candidate.player.history.orEmpty())?.let { candidate.player.id to it }
                    } catch (_: IOException) {
                        null
                    }
                }
            }.awaitAll().filterNotNull().toMap()
    }

    /** For a player whose page is open and has loaded everything already. */
    fun forecast(competition: String, page: PlayerPage): Forecast? {
        val model = report(competition)?.value?.takeIf { it.adopted } ?: return null
        val (first, values) = daily(page.values) ?: return null
        return forecast(model, first, values, page.seasons.lastOrNull()?.matches.orEmpty().mapNotNull { it.played() })
    }

    private fun forecast(model: ValueReport, firstDay: Int, values: List<Long>, history: List<PlayedMatch>): Forecast? {
        val today = firstDay + values.size - 1
        // As in training: a match after the last known value has not moved it yet.
        val matches = history.filter { it.date in 1..today }.sortedBy { it.date }
        val played = matches.filter { it.minutes > 0 }
        val average = if (played.isEmpty()) 0.0 else played.map { it.points }.average()
        return ValueModel.input(values, average, matches.lastOrNull(), today)?.let(model::forecast)
    }

    private suspend fun values(competition: String, player: String): Values {
        // Values change at 22:00 German time; a quarter of an hour later they are surely filed.
        val evening = clock.instant().atZone(BERLIN).minusHours(22).minusMinutes(15).toLocalDate().toEpochDay().toInt()
        recent["$competition/$player"]?.takeIf { it.evening == evening }?.let { return it }
        val (first, values) = daily(api.valueHistory(competition, player)) ?: (0 to emptyList())
        return Values(evening, first, values).also { recent["$competition/$player"] = it }
    }

    private suspend fun past(competition: String, player: PlayerFacts): PastPlayer = coroutineScope {
        val performance = async { api.performance(competition, player.id) }
        val (first, values) = daily(api.valueHistory(competition, player.id, 365)) ?: (0 to emptyList())
        // Older seasons lie before the first known market value.
        val matches = performance.await().seasons.takeLast(2).flatMap { season ->
            val finished = season.matches.filter { it.matchStatus and FINISHED != 0 }.sortedBy { it.kickoff }
            // Kickbase leaves his club out where he was not in the squad, so the one before counts.
            var club = finished.firstNotNullOfOrNull { it.team } ?: player.teamId
            finished.mapNotNull { match ->
                club = match.team ?: club
                val home = match.home == club
                val date = match.date() ?: return@mapNotNull null
                val own = (if (home) match.homeGoals else match.awayGoals) ?: return@mapNotNull null
                val other = (if (home) match.awayGoals else match.homeGoals) ?: return@mapNotNull null
                if (!home && match.away != club) null
                else match.played()?.let {
                    PastMatch(season.title, match.day, date, it.role, it.minutes, it.points, club, if (home) match.away else match.home, home, own, other)
                }
            }
        }.sortedBy { it.date }
        PastPlayer(player.id, player.position, matches, first, values)
    }

    /** One value per day since he was last without one; a missing day repeats the day before. */
    private fun daily(points: List<ValuePointDto>): Pair<Int, List<Long>>? {
        val sorted = points.sortedBy { it.day }.let { all -> all.drop(all.indexOfLast { it.value <= 0 } + 1) }
        if (sorted.isEmpty()) return null
        val first = sorted.first().day
        val known = sorted.associate { it.day to it.value }
        var last = sorted.first().value
        return first to (first..sorted.last().day).map { day -> (known[day] ?: last).also { last = it } }
    }

    private fun name(competition: String) = "learned-$competition.json"

    private companion object {
        const val FINISHED = 2
        val BERLIN: ZoneId = ZoneId.of("Europe/Berlin")
    }
}

internal fun PerformanceMatchDto.date(): Int? =
    try { (Instant.parse(kickoff).epochSecond / 86400).toInt() } catch (_: DateTimeParseException) { null }

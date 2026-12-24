package app.kickscout.data

import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import java.io.IOException
import java.time.Clock
import java.time.Duration
import java.time.Instant
import java.time.format.DateTimeParseException

enum class Phase { UPCOMING, RUNNING, FINISHED, POSTPONED }

data class LiveMatch(val home: String, val away: String, val homeGoals: Int?, val awayGoals: Int?, val kickoff: Instant?, val minute: String?, val phase: Phase)
data class LivePlayer(val id: String, val name: String, val points: Int, val captain: Boolean, val phase: Phase)
data class LiveManager(
    val id: String, val name: String, val me: Boolean, val points: Int, val seasonPoints: Int,
    /** Empty when Kickbase did not show his line-up; then [points] may lag behind. */
    val players: List<LivePlayer>,
    /** Kickbase gives him nothing this matchday, for example because he started it in debt. */
    val blocked: Boolean,
) {
    val toPlay get() = players.count { it.phase == Phase.UPCOMING }
    val playing get() = players.count { it.phase == Phase.RUNNING }
}

data class Live(val day: Int, val matches: List<LiveMatch>, val managers: List<LiveManager>, val at: Instant) {
    /** A match that should have begun counts too: Kickbase can lag behind the kick-off. */
    val running = matches.any {
        it.phase == Phase.RUNNING || it.phase == Phase.UPCOMING && it.kickoff != null && it.kickoff <= at && Duration.between(it.kickoff, at) < Duration.ofHours(3)
    }
    val started = matches.any { it.phase == Phase.RUNNING || it.phase == Phase.FINISHED }
}

/** The matchday as it stands: one request per manager and two more. */
class LiveReader(private val api: KickbaseApi, private val clock: Clock = Clock.systemUTC()) {
    suspend fun read(league: LeagueDto): Live = coroutineScope {
        val days = api.matchdays(league.competitionId)
        val day = days.current ?: throw IOException("Kickbase did not say which matchday it is.")
        val ranking = api.ranking(league.id, day)
        val me = api.session?.userId
        val managers = ranking.map { user ->
            async {
                val center = try { api.teamCenter(league.id, user.id, day) } catch (_: IOException) { null }
                val players = center?.players.orEmpty().filter { it.id.isNotEmpty() }.map {
                    LivePlayer(it.id, it.name, it.points ?: 0, it.captain, phase(it.matchStatus))
                }
                val row = center?.users?.find { it.id == user.id }
                val blocked = row?.pointsAllowed == false
                // The totals in the ranking follow with a delay, the players' own points are live.
                val points = if (players.isEmpty() || blocked) row?.matchdayPoints ?: user.matchdayPoints
                else players.sumOf { it.points * if (it.captain) 2 else 1 }
                LiveManager(user.id, user.name.trim(), user.id == me, points, user.points - user.matchdayPoints + points, players, blocked)
            }
        }.awaitAll().sortedWith(compareByDescending<LiveManager> { it.points }.thenByDescending { it.seasonPoints })
        val matches = days.days.filter { it.day == day }.flatMap { it.matches }.sortedBy { it.kickoff }.map {
            val kickoff = try { Instant.parse(it.kickoff) } catch (_: DateTimeParseException) { null }
            LiveMatch(it.homeSymbol, it.awaySymbol, it.homeGoals, it.awayGoals, kickoff, it.minute?.ifBlank { null }, phase(it.status))
        }
        Live(day, matches, managers, clock.instant())
    }

    /** A set of flags; these are the web client's meanings. */
    private fun phase(status: Int) = when {
        status == 0 -> Phase.UPCOMING
        status and 16 != 0 -> Phase.POSTPONED
        status and 2 != 0 -> Phase.FINISHED
        else -> Phase.RUNNING
    }
}

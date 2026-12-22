package app.kickscout.data

import app.kickscout.score.BestEleven
import app.kickscout.score.Fixture
import app.kickscout.score.PlayedMatch
import app.kickscout.score.PlayerFacts
import app.kickscout.score.PriceCurve
import app.kickscout.score.Role
import app.kickscout.score.ScoreCard
import app.kickscout.score.Scorer
import app.kickscout.score.TeamForm
import app.kickscout.score.TeamStrength
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import java.io.IOException
import java.time.Clock
import java.time.Instant
import java.time.format.DateTimeParseException
import java.util.concurrent.atomic.AtomicInteger

data class Listing(
    val price: Long, val expiresAt: Instant?,
    /** The selling manager; null for Kickbase's own listings, the only ones the highest bid wins by itself. */
    val seller: String?,
    val myOffer: Long?, val myOfferId: String?,
)

/** [needed]: selling him would leave no legal line-up. */
data class Owned(val profit: Long?, val needed: Boolean, val listed: Boolean, val offers: List<OfferDto>)

data class Candidate(val player: PlayerFacts, val card: ScoreCard, val listing: Listing?, val owned: Owned?) {
    val price get() = listing?.price ?: player.marketValue
}

data class Snapshot(
    val league: LeagueDto,
    val budget: BudgetDto,
    val candidates: List<Candidate>,
    /** Requests that failed without stopping the refresh. */
    val gaps: Int,
    internal val scorer: Scorer,
    internal val fixtures: Map<String, List<Fixture>>,
    internal val seasonStart: String,
    internal val clubs: Clubs,
    val watched: Set<String>,
) {
    val buy = candidates.filter { it.listing != null && it.owned == null }.sortedByDescending { it.card.total }
    val sell = candidates.filter { it.owned != null }.sortedBy { it.card.total }
    val all = candidates.sortedByDescending { it.card.total }
    val eleven = BestEleven.of(sell.map { it.player to it.card })
}

/** The part of a refresh that a bid or a sale does not change, about nine tenths of the requests. */
class Clubs(val table: List<TableRowDto>, val teams: List<TeamDto>, val matches: List<MatchDto>, val gaps: Int)

/** What the player's own page shows beyond his score. */
data class PlayerPage(
    val profile: PlayerDto?, val seasons: List<SeasonDto>, val values: List<ValuePointDto>, val transfers: List<PlayerTransferDto>,
    /** Club id to abbreviation, for the opponents of past matches. */
    val clubs: Map<String, String>,
)

class Scout(private val api: KickbaseApi, private val clock: Clock = Clock.systemUTC()) {

    /** With [previous], only what a trade can change is read again. */
    suspend fun load(league: LeagueDto, previous: Snapshot? = null): Snapshot = coroutineScope {
        val gaps = AtomicInteger()
        val marketJob = async { api.market(league.id) }
        val squadJob = async { api.squad(league.id) }
        val budget = async { api.budget(league.id) }
        val watched = async { optional(gaps) { api.watchlist(league.id) } }
        val clubs = previous?.clubs ?: clubs(league)
        gaps.addAndGet(clubs.gaps)
        val table = clubs.table
        val teams = clubs.teams
        val matches = clubs.matches
        val squad = squadJob.await().associateBy { it.id }
        val market = marketJob.await().associateBy { it.id }

        val symbols = matches.flatMap { listOf(it.home to it.homeSymbol, it.away to it.awaySymbol) }.toMap()
        val names = table.associate { it.teamId to it.name }
        fun team(id: String) = symbols[id]?.ifEmpty { null } ?: names[id].orEmpty()

        // The club lists cover everyone; market and squad add what only they know, and stand in for
        // a club whose list could not be loaded.
        val facts = LinkedHashMap<String, PlayerFacts>()
        teams.flatMap { it.players }.forEach { p ->
            facts[p.id] = PlayerFacts(
                p.id, p.lastName, p.teamId, team(p.teamId), p.position, p.status, null, p.marketValue,
                p.averagePoints ?: 0, p.totalPoints, p.weekChange, probability = p.probability.known(),
            )
        }
        market.values.forEach { p ->
            val known = facts[p.id]
            facts[p.id] = PlayerFacts(
                p.id, "${p.firstName} ${p.lastName}".trim(), p.teamId, team(p.teamId), p.position, p.status, null,
                p.marketValue, p.averagePoints ?: 0, p.totalPoints, known?.weekChange,
                probability = p.probability.known() ?: known?.probability,
            )
        }
        squad.values.forEach { p ->
            val known = facts[p.id]
            facts[p.id] = PlayerFacts(
                p.id, known?.name ?: p.lastName, p.teamId, team(p.teamId), p.position, p.status, null, p.marketValue,
                p.averagePoints ?: 0, p.totalPoints, p.weekChange ?: known?.weekChange, p.dayChange,
                probability = p.probability.known() ?: known?.probability,
            )
        }

        val values = teams.associate { it.id to it.squadValue }
        val typicalValue = values.values.sorted().let { it.getOrNull(it.size / 2) } ?: 0
        val strength = TeamStrength(
            table.map {
                TeamForm(it.teamId, it.points, it.matches, it.goalDifference, values[it.teamId] ?: typicalValue)
            },
        )
        val scorer = Scorer(PriceCurve(facts.values.toList()), strength)
        val fixtures = upcoming(matches, ::team)
        val seasonStart = matches.map { it.kickoff }.filter { it.isNotEmpty() }.minOrNull().orEmpty()

        // The match history costs two or three requests per player, so only those a decision is due on.
        val now = clock.instant()
        val detailed = (market.keys + squad.keys)
            .map { id ->
                val known = previous?.candidates?.find { it.player.id == id }?.player?.takeIf { it.history != null }
                async {
                    val fresh = facts.getValue(id)
                    id to (known?.copy(marketValue = fresh.marketValue, status = fresh.status) ?: details(league, fresh, seasonStart, gaps))
                }
            }
            .awaitAll().toMap()

        val counts = squad.values.groupingBy { it.position }.eachCount()
        val candidates = (facts + detailed).values.filter { it.status and LEFT_LEAGUE == 0 || it.id in squad }.map { p ->
            val listing = market[p.id]?.takeIf { it.seller?.id.isNullOrEmpty() || it.seller?.id != api.session?.userId }
                ?.let {
                    Listing(
                        it.price ?: it.marketValue, it.expiresInSeconds?.let(now::plusSeconds),
                        it.seller?.name?.ifEmpty { null },
                        it.myOffer.takeIf { _ -> it.hasMyOffer }, it.myOfferId.takeIf { _ -> it.hasMyOffer },
                    )
                }
            val owned = squad[p.id]?.let {
                Owned(it.profit, (counts[it.position] ?: 0) <= (MINIMUM[it.position] ?: 0), it.onMarket || p.id in market,
                    market[p.id]?.offers.orEmpty().filter { offer -> offer.id.isNotEmpty() && offer.price > 0 }.sortedByDescending { offer -> offer.price })
            }
            val price = listing?.price ?: p.marketValue
            Candidate(p, scorer.score(p, price, fixtures[p.teamId].orEmpty()), listing, owned)
        }
        Snapshot(league, budget.await(), candidates, gaps.get(), scorer, fixtures, seasonStart, clubs, watched.await().orEmpty())
    }

    private suspend fun clubs(league: LeagueDto): Clubs = coroutineScope {
        val gaps = AtomicInteger()
        val matches = async { api.matches(league.competitionId) }
        val table = api.table(league.competitionId)
        val teams = table.map { row -> async { optional(gaps) { api.team(league.competitionId, row.teamId, league.id) } } }
        Clubs(table, teams.awaitAll().filterNotNull(), matches.await(), gaps.get())
    }

    suspend fun page(snapshot: Snapshot, id: String): PlayerPage = coroutineScope {
        val gaps = AtomicInteger()
        val league = snapshot.league
        val profile = async { optional(gaps) { api.player(league.id, id) } }
        val performance = async { optional(gaps) { api.performance(league.competitionId, id) } }
        val values = async { optional(gaps) { api.valueHistory(league.competitionId, id, 365) } }
        val transfers = async { optional(gaps) { api.playerTransfers(league.id, id) } }
        PlayerPage(
            profile.await(),
            performance.await()?.seasons.orEmpty().filter { season -> season.matches.any { it.matchStatus and FINISHED != 0 } },
            values.await().orEmpty().filter { it.value > 0 }.sortedBy { it.day }, transfers.await().orEmpty(),
            snapshot.clubs.table.associate { it.teamId to it.name } +
                snapshot.clubs.matches.flatMap { listOf(it.home to it.homeSymbol, it.away to it.awaySymbol) },
        )
    }

    /** Turns an estimated score into a full one. */
    suspend fun complete(snapshot: Snapshot, candidate: Candidate): Snapshot {
        val player = details(snapshot.league, candidate.player, snapshot.seasonStart, AtomicInteger())
        val card = snapshot.scorer.score(player, candidate.price, snapshot.fixtures[player.teamId].orEmpty())
        val full = candidate.copy(player = player, card = card)
        return snapshot.copy(candidates = snapshot.candidates.map { if (it.player.id == player.id) full else it })
    }

    private suspend fun details(
        league: LeagueDto, player: PlayerFacts, seasonStart: String, gaps: AtomicInteger,
    ): PlayerFacts = coroutineScope {
        val performance = async { optional(gaps) { api.performance(league.competitionId, player.id) } }
        val profile = async { optional(gaps) { api.player(league.id, player.id) } }
        // The 7-day trend is a member feature in Kickbase's own client, which may hide it as 0 or by
        // leaving it out. The value history has the same number.
        val week = if (player.weekChange.let { it == null || it == 0L } && player.marketValue > PriceCurve.FLOOR) {
            optional(gaps) { api.valueHistory(league.competitionId, player.id) }
                ?.sortedBy { it.day }?.takeIf { it.size > 7 }?.let { it.last().value - it[it.size - 8].value }
        } else null
        val detail = profile.await()
        player.copy(
            name = if (detail == null || detail.firstName.isEmpty() || ' ' in player.name) player.name
            else "${detail.firstName} ${player.name}",
            statusText = detail?.statusText?.ifBlank { null },
            dayChange = detail?.dayChange ?: player.dayChange,
            weekChange = week ?: player.weekChange,
            probability = detail?.probability.known() ?: player.probability,
            history = performance.await()?.let { history(it, seasonStart) },
        )
    }

    private fun history(performance: PerformanceDto, seasonStart: String) = performance.seasons
        // By date and not "the last season": for a newcomer the last one on file is a year old.
        .flatMap { it.matches }.filter { it.matchStatus and FINISHED != 0 && it.kickoff >= seasonStart }
        .sortedBy { it.kickoff }
        .map {
            val role = when (it.role) { 5 -> Role.START; 3 -> Role.SUB; 4 -> Role.BENCH; else -> Role.ABSENT }
            PlayedMatch(it.day, role, it.minutes?.filter(Char::isDigit)?.toIntOrNull() ?: 0, it.points)
        }

    private fun upcoming(matches: List<MatchDto>, team: (String) -> String): Map<String, List<Fixture>> {
        val now = clock.instant()
        // Late in the season whole matchdays share one provisional kick-off, hence the second key.
        val open = matches.filter { it.status != FINISHED && instant(it.kickoff)?.isAfter(now) == true }
            .sortedWith(compareBy({ it.kickoff }, { it.day }))
        return open.flatMap {
            listOf(
                it.home to Fixture(it.day, team(it.away), it.away, home = true),
                it.away to Fixture(it.day, team(it.home), it.home, home = false),
            )
        }.groupBy({ it.first }, { it.second })
    }

    private fun instant(text: String) = try { Instant.parse(text) } catch (_: DateTimeParseException) { null }

    /** One club or player that fails should not cost the user the other five hundred. */
    private suspend fun <T> optional(gaps: AtomicInteger, block: suspend () -> T): T? = try {
        block()
    } catch (_: IOException) {
        gaps.incrementAndGet()
        null
    }

    private fun Int?.known() = this?.takeIf { it in 1..5 }

    private companion object {
        const val FINISHED = 2
        const val LEFT_LEAGUE = 128
        /** The fewest per position across Kickbase's formations: 5-4-1, 3-4-3, 4-2-4. */
        val MINIMUM = mapOf(1 to 1, 2 to 3, 3 to 2, 4 to 1)
    }
}

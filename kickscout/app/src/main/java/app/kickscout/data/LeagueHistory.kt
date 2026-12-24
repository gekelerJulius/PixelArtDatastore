package app.kickscout.data

import app.kickscout.score.Auction
import app.kickscout.score.BidModel
import app.kickscout.score.growth
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import java.io.File
import java.io.IOException
import java.time.Clock
import java.time.Duration
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeParseException
import java.util.concurrent.atomic.AtomicInteger

data class Rival(
    val id: String, val name: String, val me: Boolean, val points: Int, val teamValue: Long,
    /** Start money minus purchases plus sales: bonuses are invisible, so usually a little too low. */
    val money: Long,
    val auctionsWon: Int, val medianPremium: Double?,
    /** Ids of his players; empty when Kickbase did not say. */
    val squad: List<String>,
    /** This season's sales of players he had bought, newest first. Players from the draft had no price, so they are left out. */
    val deals: List<Deal> = emptyList(),
)

data class Deal(val player: String, val bought: Long, val sold: Long, val date: String) {
    val profit get() = sold - bought
}

internal fun deals(transfers: List<ManagerTransferDto>): List<Deal> {
    val paid = HashMap<String, Long>()
    return transfers.sortedBy { it.date }.mapNotNull {
        when (it.type) {
            1 -> { paid[it.playerId] = it.price; null }
            2 -> paid.remove(it.playerId)?.let { price -> Deal(it.playerId, price, it.price, it.date) }
            else -> null
        }
    }.reversed()
}

data class LeagueHistory(val rivals: List<Rival>, val model: BidModel?, val auctions: Int) {
    /** Player id to the manager who has him. */
    val owners = rivals.flatMap { rival -> rival.squad.map { it to rival } }.toMap()
}

interface TextStore {
    fun read(name: String): String?
    fun write(name: String, text: String)
    fun delete(name: String)
}

class FileStore(private val folder: File) : TextStore {
    override fun read(name: String) = File(folder, name).takeIf { it.exists() }?.readText()
    override fun write(name: String, text: String) {
        // Renamed into place, so that a kill halfway leaves the old file and not half a new one.
        val temporary = File(folder, "$name.tmp").apply { writeText(text) }
        if (!temporary.renameTo(File(folder, name))) throw IOException("Could not save $name")
    }
    override fun delete(name: String) { File(folder, name).delete() }
}

/** Transfers and past market values never change, so each is fetched once and kept on the phone. */
@Serializable
private data class Archive(
    val transfers: Map<String, List<ManagerTransferDto>> = emptyMap(),
    /** "player@date" to value and weekly growth on the day of that purchase; value 0 when unknown. */
    val valuations: Map<String, Valuation> = emptyMap(),
    /** Kickbase listings this phone has seen that have not been settled yet. */
    val open: List<Seen> = emptyList(),
    /** Seen listings that ended without a buyer. No transfer list shows these. */
    val unsold: List<Seen> = emptyList(),
)
@Serializable private data class Valuation(val value: Long, val growth: Double)
@Serializable private data class Seen(val player: String, val ends: Long, val value: Long, val growth: Double)

/** Reads what the league's managers paid in the past and learns from it what a bid has to be. */
class HistoryReader(private val api: KickbaseApi, private val store: TextStore, private val clock: Clock = Clock.systemUTC()) {
    private val json = Json { ignoreUnknownKeys = true }

    suspend fun read(snapshot: Snapshot, progress: (Int, Int) -> Unit = { _, _ -> }): LeagueHistory = coroutineScope {
        val league = snapshot.league
        val file = "history-${league.id}.json"
        val old = withContext(Dispatchers.IO) { load(file) }
        val now = clock.instant()
        val since = now.minus(Duration.ofDays(REACH_DAYS)).toString()

        val overview = api.overview(league.id)
        val ranking = api.ranking(league.id).associateBy { it.id }
        // One manager missing would turn his purchases into "nobody bid", so a failure here ends the read.
        val transfers = overview.managers.map { manager ->
            async { manager.id to transfers(league.id, manager.id, old.transfers[manager.id].orEmpty(), since) }
        }.awaitAll().toMap()

        val squads = overview.managers.map { manager ->
            async { manager.id to try { api.managerSquad(league.id, manager.id) } catch (_: IOException) { emptyList() } }
        }.awaitAll().toMap()

        val purchases = transfers.flatMap { (manager, list) ->
            list.filter { it.isAuction && it.date >= since }.map { manager to it }
        }.sortedByDescending { it.second.date }.take(MOST_AUCTIONS)

        val missing = purchases.map { it.second }.filter { it.key !in old.valuations }.groupBy { it.playerId }.toList()
        val done = AtomicInteger()
        val fresh = missing.map { (player, list) ->
            async {
                val points = try {
                    api.valueHistory(league.competitionId, player, 365).associate { it.day to it.value }
                } catch (_: IOException) {
                    null // Asked again next time.
                }
                progress(done.incrementAndGet(), missing.size)
                points?.let { list.map { transfer -> transfer.key to valuation(transfer, it) } }.orEmpty()
            }
        }.awaitAll().flatten().toMap()
        val valuations = old.valuations + fresh

        val (settled, open) = (old.open + listings(snapshot)).groupBy { it.player to it.ends / 7200 }.map { it.value.last() }
            .partition { it.ends < now.epochSecond - 3600 }
        val unsold = settled.filter { seen ->
            transfers.values.none { list ->
                list.any {
                    it.playerId == seen.player && it.type == BOUGHT &&
                        (instant(it.date)?.epochSecond ?: 0) in seen.ends - 7200..seen.ends + 43200
                }
            }
        }
        val archive = Archive(transfers, valuations, open, (old.unsold + unsold).filter { it.ends > now.epochSecond - REACH_DAYS * 86400 })
        withContext(Dispatchers.IO) { store.write(file, json.encodeToString(Archive.serializer(), archive)) }

        val me = api.session?.userId
        val auctions = purchases.mapNotNull { (manager, transfer) ->
            val then = valuations[transfer.key]?.takeIf { it.value > 0 } ?: return@mapNotNull null
            val day = instant(transfer.date)?.let { it.epochSecond / 86400 } ?: return@mapNotNull null
            manager to Auction(day, then.value, then.growth, transfer.price, mine = manager == me)
        }
        val evidence = auctions.map { it.second } + archive.unsold.map { Auction(it.ends / 86400, it.value, it.growth, null, false) }
        val model = withContext(Dispatchers.Default) { BidModel.fit(evidence) }
        val won = auctions.groupBy({ it.first }, { it.second })
        val rivals = overview.managers.map { manager ->
            val season = transfers.getValue(manager.id).filter { it.date >= overview.seasonStart }
            Rival(
                manager.id, manager.name.trim(), manager.id == me, ranking[manager.id]?.points ?: 0, ranking[manager.id]?.teamValue ?: 0,
                overview.startBudget + season.sumOf { if (it.type == SOLD) it.price else if (it.type == BOUGHT) -it.price else 0L },
                won[manager.id]?.size ?: 0,
                won[manager.id]?.map { (it.price!! - it.marketValue) * 100.0 / it.marketValue }?.sorted()?.let { it[it.size / 2] },
                squads[manager.id].orEmpty(), deals(season),
            )
        }.sortedByDescending { it.points }
        LeagueHistory(rivals, model, evidence.count { it.rivalBidKnown })
    }

    /** Newest first, page by page, until a page reaches what is already known or a year back. */
    private suspend fun transfers(league: String, manager: String, known: List<ManagerTransferDto>, since: String): List<ManagerTransferDto> {
        val seen = known.toSet()
        val new = mutableListOf<ManagerTransferDto>()
        for (page in 0 until 40) {
            val items = api.managerTransfers(league, manager, new.size)
            // Twins (same player, second and price) cannot happen, so set membership is identity enough.
            new += items
            if (items.isEmpty() || items.any { it in seen } || items.last().date < since) break
        }
        return (new + known).distinct()
    }

    private fun listings(snapshot: Snapshot) = snapshot.candidates.mapNotNull { candidate ->
        val ends = candidate.listing?.takeIf { it.seller == null }?.expiresAt?.epochSecond ?: return@mapNotNull null
        val player = candidate.player
        Seen(player.id, ends, player.marketValue, growth(player.weekChange, player.marketValue))
    }

    private fun valuation(transfer: ManagerTransferDto, points: Map<Int, Long>): Valuation {
        // Values change at 22:00 German time and are filed under that date, so until then the day before counts.
        val day = instant(transfer.date)?.atZone(BERLIN)?.minusHours(22)?.toLocalDate()?.toEpochDay()?.toInt()
        val value = day?.let { points[it] ?: points[it - 1] } ?: 0
        val before = day?.let { points[it - 7] }
        return Valuation(value, before?.let { growth(value - it, value) } ?: 0.0)
    }

    private fun load(file: String) = try {
        store.read(file)?.let { json.decodeFromString(Archive.serializer(), it) } ?: Archive()
    } catch (_: SerializationException) {
        Archive() // Written by another version: everything but the seen listings can be fetched again.
    }

    /** Only a purchase from Kickbase is an auction; between managers the seller picks a price. */
    private val ManagerTransferDto.isAuction get() = type == BOUGHT && otherManager == null && price > 0
    private val ManagerTransferDto.key get() = "$playerId@$date"
    private fun instant(text: String) = try { Instant.parse(text) } catch (_: DateTimeParseException) { null }

    private companion object {
        const val BOUGHT = 1
        const val SOLD = 2
        const val REACH_DAYS = 360L
        /** Each may cost a request the first time. */
        const val MOST_AUCTIONS = 300
        val BERLIN: ZoneId = ZoneId.of("Europe/Berlin")
    }
}

package app.kickscout.data

import app.kickscout.score.BestEleven
import app.kickscout.score.BidModel
import app.kickscout.score.growth
import java.time.Duration
import java.time.Instant

/** Buying [buy], if need be paid for by selling [sell] to Kickbase, adds [gain] points per match to the best eleven. */
data class Idea(val buy: Candidate, val price: Long, val sell: Candidate?, val gain: Int)

/** Points per match he would add to the user's best eleven over the next five matches; null without a full eleven. */
fun Snapshot.gain(candidate: Candidate, without: Candidate? = null): Int? {
    val squad = sell.filter { it !== without }.map { it.player to it.card }
    val now = BestEleven.of(sell.map { it.player to it.card }, HORIZON) ?: return null
    val then = BestEleven.of(squad + (candidate.player to candidate.card), HORIZON) ?: return null
    return then.expected - now.expected
}

/** The transfers that would improve the eleven most and that the user can pay for. */
fun Snapshot.ideas(model: BidModel?): List<Idea> {
    // Open bids are money already spoken for.
    val money = budget.afterBids ?: budget.budget
    return buy.filter { it.listing?.myOffer == null && it.listing?.ended(loadedAt) == false }.mapNotNull { candidate ->
        val price = model?.priceFor(candidate, 0.8) ?: candidate.price
        val sales = listOf(null) + sell.filter { it.owned?.listed == false }
        sales.filter { money + (it?.player?.marketValue ?: 0) >= price }
            .mapNotNull { sold -> gain(candidate, sold)?.let { Idea(candidate, price, sold, it) } }
            // For the same gain rather sell nobody, and else the cheapest.
            .maxWithOrNull(compareBy({ it.gain }, { it.sell == null }, { -(it.sell?.player?.marketValue ?: 0) }))
    }.filter { it.gain >= WORTH_IT }.sortedByDescending { it.gain }.take(4)
}

internal fun Listing.ended(now: Instant) = expiresAt != null && expiresAt <= now

/** Only Kickbase's own listings go to the highest bid by themselves, so only those can be predicted. */
internal fun BidModel.priceFor(candidate: Candidate, chance: Double): Long? =
    if (candidate.listing == null || candidate.listing.seller != null) null
    else priceFor(chance, candidate.player.marketValue, growth(candidate.player.weekChange, candidate.player.marketValue))

/** What saving the best eleven would change in the line-up set in Kickbase. */
data class LineupChange(val incoming: List<Candidate>, val outgoing: List<Candidate>, val gain: Int)

fun Snapshot.lineupChange(): LineupChange? {
    val best = eleven ?: return null
    val expected = (best.picks + best.bench).associate { it.player.id to it.expected }
    val chosen = best.picks.map { it.player.id }.toSet()
    val set = lineup.map { it.player.id }.toSet()
    return LineupChange(
        sell.filter { it.player.id in chosen - set }, lineup.filter { it.player.id !in chosen },
        best.expected - lineup.sumOf { expected[it.player.id] ?: 0 },
    )
}

enum class TaskKind { OFFER, MONEY, LINEUP, BID, LISTED }

/** Something that waits for the user. The [key] stays the same for as long as it is the same matter. */
data class Task(val kind: TaskKind, val key: String, val title: String, val text: String, val player: String? = null)

fun Snapshot.tasks(model: BidModel?, now: Instant, money: (Long) -> String): List<Task> = buildList {
    val day = matchday?.day ?: 0
    for (candidate in sell) for (offer in candidate.owned!!.offers) {
        val gap = offer.price - candidate.player.marketValue
        add(
            Task(
                TaskKind.OFFER, "offer:${offer.id}:${offer.price}", "${money(offer.price)} offered for ${candidate.player.name}",
                "By ${offer.userName.ifEmpty { "Kickbase" }}, " +
                    (if (gap >= 0) "${money(gap)} above" else "${money(-gap)} below") + " his market value.",
                candidate.player.id,
            ),
        )
    }
    val afterBids = budget.afterBids ?: budget.budget
    if (budget.budget < 0) {
        add(Task(TaskKind.MONEY, "money:$day", "Your budget is ${money(budget.budget)}", "Below zero at kick-off, your team scores no points."))
    } else if (afterBids < 0) {
        add(Task(TaskKind.MONEY, "bids:$day", "Your bids add up to more than you have", "If all of them win you are at ${money(afterBids)}."))
    }
    val change = lineupChange()
    if (change != null && change.incoming.isNotEmpty()) {
        val out = change.outgoing.filter { it.player.probability == 5 }
        when {
            lineup.size < 11 -> add(Task(TaskKind.LINEUP, "lineup:$day", "Your line-up has ${lineup.size} of 11 players", "The best eleven is ready on the Team page."))
            change.gain >= WORTH_IT || out.isNotEmpty() -> add(
                Task(
                    TaskKind.LINEUP, "lineup:$day", "Your line-up could score about ${change.gain} points more",
                    "In: ${change.incoming.joinToString { it.player.name }}. Out: ${change.outgoing.joinToString { it.player.name }}.",
                ),
            )
        }
    }
    if (model != null) for (candidate in buy) {
        val listing = candidate.listing!!
        val bid = listing.myOffer ?: continue
        val price = model.priceFor(candidate, 0.8) ?: continue
        val player = candidate.player
        val chance = model.chance(bid, player.marketValue, growth(player.weekChange, player.marketValue))
        if (chance >= 0.5 || listing.ended(now)) continue
        add(
            Task(
                TaskKind.BID, "bid:${player.id}:$bid", "Your bid on ${player.name} will probably lose",
                "${money(bid)} has about a ${(chance * 100).toInt().coerceAtLeast(1)}% chance. ${money(price)} would have 80%.", player.id,
            ),
        )
    }
}

/** What is worth a notification: offers, trouble shortly before kick-off, and players the user waits for. */
fun Snapshot.alerts(now: Instant, money: (Long) -> String): List<Task> {
    val soon = matchday != null && Duration.between(now, matchday.kickoff) < Duration.ofHours(24)
    val urgent = tasks(null, now, money).filter { it.kind == TaskKind.OFFER || soon }
    val listed = buy.filter { !it.listing!!.ended(now) && (it.player.id in watched || it.card.total >= HOT) }.map {
        Task(
            // Half-days, because the remaining time is only known to within seconds.
            TaskKind.LISTED, "listed:${it.player.id}:${(it.listing!!.expiresAt?.epochSecond ?: 0) / 43200}",
            "${it.player.name} is on the market",
            "Score ${it.card.total}, ${money(it.price)}" + if (it.player.id in watched) ", on your watchlist." else ".", it.player.id,
        )
    }
    return urgent + listed
}

private const val HORIZON = 5
/** Points per match; below that the difference is smaller than the estimate's own error. */
private const val WORTH_IT = 5
private const val HOT = 78

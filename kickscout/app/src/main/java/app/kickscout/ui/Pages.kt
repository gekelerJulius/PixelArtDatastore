package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Snapshot
import app.kickscout.data.gain
import app.kickscout.score.Factor
import kotlin.math.min

/** The pages over the tabs. */
enum class Page { COMPARE, DEALS, CHECK, RIVAL }

internal val Factor.icon get() = when (this) {
    Factor.POINTS -> R.drawable.i_bar_chart
    Factor.VALUE -> R.drawable.i_savings
    Factor.STARTS -> R.drawable.i_event_available
    Factor.FIXTURES -> R.drawable.i_stadium
    Factor.MOMENTUM -> R.drawable.i_trending_up
    Factor.FORM -> R.drawable.i_bolt
}
internal val Factor.short get() = when (this) {
    Factor.POINTS -> "Points"
    Factor.VALUE -> "Value"
    Factor.STARTS -> "Starts"
    Factor.FIXTURES -> "Opponents"
    Factor.MOMENTUM -> "Trend"
    Factor.FORM -> "Form"
}

/** Two players next to each other; the better number of each line stands out. */
@Composable
internal fun Compare(snapshot: Snapshot, chosen: List<String>, onChoose: (Int, String) -> Unit, onComplete: (List<String>) -> Unit, onOpen: (String) -> Unit) {
    var picking by remember { mutableStateOf<Int?>(null) }
    val pair = List(2) { i -> chosen.getOrNull(i)?.let { id -> snapshot.candidates.find { it.player.id == id } } }
    LaunchedEffect(chosen) { onComplete(chosen.filter { it.isNotEmpty() }) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(EDGE, 8.dp, EDGE, 24.dp), Arrangement.spacedBy(12.dp)) {
        Row(Modifier.height(IntrinsicSize.Max), Arrangement.spacedBy(12.dp)) {
            pair.forEachIndexed { i, candidate -> Slot(candidate, Modifier.weight(1f).fillMaxHeight()) { picking = i } }
        }
        val (a, b) = pair
        if (a != null && b != null) {
            Panel(Modifier.fillMaxWidth(), padding = 0.dp) {
                Factor.entries.forEachIndexed { i, factor ->
                    fun Candidate.of() = card.factors.find { it.factor == factor }?.value
                    if (i > 0) HorizontalDivider(Modifier.padding(horizontal = 16.dp), color = MaterialTheme.colorScheme.outlineVariant)
                    Line(factor.icon, factor.short, a.of(), b.of())
                }
            }
            Panel(Modifier.fillMaxWidth(), padding = 0.dp) {
                if (a.owned == null && b.owned == null) {
                    val gains = remember(snapshot, a, b) { snapshot.gain(a) to snapshot.gain(b) }
                    Line(R.drawable.i_groups, "Your eleven", gains.first, gains.second) { if (it > 0) "+$it" else "$it" }
                    HorizontalDivider(Modifier.padding(horizontal = 16.dp), color = MaterialTheme.colorScheme.outlineVariant)
                }
                Line(R.drawable.i_account_balance_wallet, "Price", a.price, b.price, lowerWins = true) { money(it) }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                listOf(a, b).forEach { BigButton("Open", null, Modifier.weight(1f), Look.SOFT) { onOpen(it.player.id) } }
            }
        } else Notice("Pick two players", R.drawable.i_balance)
    }
    picking?.let { slot -> Sheet({ picking = null }) { Picker(snapshot, chosen) { picking = null; onChoose(slot, it) } } }
}

@Composable
private fun Slot(candidate: Candidate?, modifier: Modifier, onClick: () -> Unit) = Panel(modifier.heightIn(min = 188.dp), onClick) {
    Column(Modifier.fillMaxSize(), Arrangement.spacedBy(8.dp, Alignment.CenterVertically), Alignment.CenterHorizontally) {
        if (candidate == null) {
            Badge(R.drawable.i_add, MaterialTheme.colorScheme.primary, 64.dp)
            Text("Choose", style = MaterialTheme.typography.titleMedium)
        } else {
            Face(candidate, 56.dp)
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text(candidate.player.name, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(if (roomy()) "${POSITIONS[candidate.player.position] ?: "?"} · ${candidate.player.team}" else candidate.player.team, color = quiet, maxLines = 1)
            }
            ScoreRing(candidate, size = 52.dp)
        }
    }
}

@Composable
private fun <T : Comparable<T>> Line(icon: Int, label: String, left: T?, right: T?, lowerWins: Boolean = false, show: (T) -> String = { "$it" }) {
    val order = if (left == null || right == null) 0 else left.compareTo(right) * if (lowerWins) -1 else 1
    val l = left?.let(show) ?: "–"
    val r = right?.let(show) ?: "–"
    Row(Modifier.fillMaxWidth().heightIn(min = 54.dp).padding(horizontal = 12.dp).clearAndSetSemantics { contentDescription = "$label: $l against $r" }, verticalAlignment = Alignment.CenterVertically) {
        @Composable fun side(text: String, wins: Boolean) = Box(Modifier.weight(1f), Alignment.Center) {
            Text(
                text, Modifier.clip(CircleShape).background(if (wins) MaterialTheme.colorScheme.secondaryContainer else Color.Transparent).padding(14.dp, 5.dp),
                style = MaterialTheme.typography.titleMedium, maxLines = 1, color = if (wins) MaterialTheme.colorScheme.onSecondaryContainer else quiet,
            )
        }
        side(l, order > 0)
        Row(Modifier.weight(if (roomy()) 1f else 0.4f), Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally), Alignment.CenterVertically) {
            Sym(icon, null, 18.dp, quiet)
            if (roomy()) Text(label, style = MaterialTheme.typography.labelLarge, maxLines = 1)
        }
        side(r, order < 0)
    }
}

@Composable
private fun Picker(snapshot: Snapshot, taken: List<String>, onPick: (String) -> Unit) {
    var query by remember { mutableStateOf("") }
    val shown = snapshot.all.filter { it.player.id !in taken && it.player.name.contains(query.trim(), ignoreCase = true) }
        // Whoever is up for a decision comes first.
        .sortedBy { it.listing == null && it.owned == null }.take(40)
    SearchField(query, Modifier.padding(EDGE, 0.dp, EDGE, 12.dp)) { query = it }
    LazyColumn(contentPadding = PaddingValues(bottom = 24.dp)) {
        if (shown.isEmpty()) item { Notice("Nobody matches", R.drawable.i_search) }
        players(shown, onOpen = onPick)
    }
}

/** What the user's sales of this season earned. */
@Composable
internal fun Deals(history: LeagueHistory?, note: String?, snapshot: Snapshot, onOpen: (String) -> Unit) {
    val deals = history?.rivals?.find { it.me }?.deals ?: return Notice(note ?: "Not loaded yet", R.drawable.i_receipt_long)
    val held = snapshot.sell.mapNotNull { it.owned?.profit }.sum()
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(top = 8.dp, bottom = 24.dp)) {
        item {
            val earned = deals.sumOf { it.profit }
            Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth(), padding = 20.dp) {
                Text("Earned by selling", color = quiet, style = MaterialTheme.typography.labelLarge)
                Text(signedMoney(earned), color = gain(earned >= 0), style = MaterialTheme.typography.displaySmall)
                Spacer(Modifier.height(12.dp))
                Row {
                    Text("Your squad so far", Modifier.weight(1f), color = quiet)
                    Text(signedMoney(held), color = gain(held >= 0), style = MaterialTheme.typography.titleSmall, maxLines = 1)
                }
            }
        }
        item {
            Heading(
                if (deals.size == 1) "1 sale" else "${deals.size} sales",
                "Selling price minus buying price, this season. Players from the draft had no price, so they are not counted.\n\n\"Your squad so far\" is what the players you have now gained since you got them.",
            )
        }
        if (deals.isEmpty()) item { Notice("No sales yet", R.drawable.i_receipt_long) }
        itemsIndexed(deals) { i, deal ->
            val player = snapshot.candidates.find { it.player.id == deal.player }
            Slice(i, deals.size, player?.let { { onOpen(deal.player) } }, if (roomy()) 68.dp else 16.dp) {
                if (roomy()) { if (player != null) Photo(player.player, 40.dp) else Badge(R.drawable.i_person, quiet) }
                Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
                    Text(player?.player?.name ?: "Left the league", style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text("${money(deal.bought)} → ${money(deal.sold)}", color = quiet)
                }
                Text(signedMoney(deal.profit), style = MaterialTheme.typography.titleMedium, color = gain(deal.profit >= 0))
            }
        }
    }
}

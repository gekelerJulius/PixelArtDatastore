package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Snapshot
import app.kickscout.data.gain
import app.kickscout.score.Factor

/** The pages behind the big buttons on Today. */
enum class Page { COMPARE, DEALS, CHECK }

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

/** Two players next to each other; the better number of each line is highlighted. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun Compare(snapshot: Snapshot, chosen: List<String>, onChoose: (Int, String) -> Unit, onComplete: (List<String>) -> Unit, onOpen: (String) -> Unit) {
    var picking by remember { mutableStateOf<Int?>(null) }
    val pair = List(2) { i -> chosen.getOrNull(i)?.let { id -> snapshot.candidates.find { it.player.id == id } } }
    LaunchedEffect(chosen) { onComplete(chosen.filter { it.isNotEmpty() }) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(12.dp), Arrangement.spacedBy(8.dp)) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            pair.forEachIndexed { i, candidate -> Slot(candidate, Modifier.weight(1f)) { picking = i } }
        }
        val (a, b) = pair
        if (a != null && b != null) {
            Line(R.drawable.i_star, "Score", a.card.total, b.card.total)
            Factor.entries.forEach { factor ->
                fun Candidate.of() = card.factors.find { it.factor == factor }?.value
                Line(factor.icon, factor.short, a.of(), b.of())
            }
            if (a.owned == null && b.owned == null) {
                val gains = remember(snapshot, a, b) { snapshot.gain(a) to snapshot.gain(b) }
                Line(R.drawable.i_groups, "For you", gains.first, gains.second) { "+$it" }
            }
            Line(R.drawable.i_account_balance_wallet, "Price", a.price, b.price, lowerWins = true) { money(it) }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(a, b).forEach { BigButton("Open", R.drawable.i_person, Modifier.weight(1f), Look.SOFT) { onOpen(it.player.id) } }
            }
        } else Notice("Pick two players", R.drawable.i_balance)
    }
    picking?.let { slot ->
        ModalBottomSheet({ picking = null }, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
            Picker(snapshot, chosen) { picking = null; onChoose(slot, it) }
        }
    }
}

@Composable
private fun Slot(candidate: Candidate?, modifier: Modifier, onClick: () -> Unit) = Panel(modifier.heightIn(min = 150.dp), onClick) {
    Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(8.dp, Alignment.CenterVertically), Alignment.CenterHorizontally) {
        if (candidate == null) {
            Sym(R.drawable.i_search, null, 44.dp, MaterialTheme.colorScheme.primary)
            Text("Choose", style = MaterialTheme.typography.titleMedium)
        } else {
            Face(candidate, 76.dp)
            Text(candidate.player.name, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(candidate.player.team, color = quiet)
        }
    }
}

@Composable
private fun <T : Comparable<T>> Line(icon: Int, label: String, left: T?, right: T?, lowerWins: Boolean = false, show: (T) -> String = { "$it" }) {
    val order = if (left == null || right == null) 0 else left.compareTo(right) * if (lowerWins) -1 else 1
    val l = left?.let(show) ?: "–"
    val r = right?.let(show) ?: "–"
    Row(
        Modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = "$label: $l against $r" }, Arrangement.spacedBy(8.dp), Alignment.CenterVertically,
    ) {
        @Composable fun side(text: String, wins: Boolean) = Text(
            text, Modifier.weight(1f).clip(RoundedCornerShape(14.dp)).background(if (wins) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainer).padding(12.dp),
            textAlign = TextAlign.Center, style = MaterialTheme.typography.titleMedium, fontWeight = if (wins) FontWeight.Bold else null, maxLines = 1,
            color = if (wins) MaterialTheme.colorScheme.onSecondaryContainer else quiet,
        )
        side(l, order > 0)
        Column(Modifier.weight(0.8f), horizontalAlignment = Alignment.CenterHorizontally) {
            Sym(icon, null, 22.dp, MaterialTheme.colorScheme.primary)
            Text(label, style = MaterialTheme.typography.labelMedium, color = quiet, maxLines = 1)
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
    OutlinedTextField(query, { query = it }, Modifier.fillMaxWidth().padding(16.dp, 0.dp, 16.dp, 8.dp), singleLine = true, label = { Text("Name") }, leadingIcon = { Sym(R.drawable.i_search) })
    LazyColumn(contentPadding = PaddingValues(bottom = 32.dp)) { items(shown, key = { it.player.id }) { PlayerRow(it) { onPick(it.player.id) } } }
}

/** What the user's sales of this season earned. */
@Composable
internal fun Deals(history: LeagueHistory?, note: String?, snapshot: Snapshot, onOpen: (String) -> Unit) {
    val deals = history?.rivals?.find { it.me }?.deals ?: return Notice(note ?: "Not loaded yet", R.drawable.i_receipt_long)
    val held = snapshot.sell.mapNotNull { it.owned?.profit }.sum()
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item {
            Row(Modifier.padding(12.dp), Arrangement.spacedBy(8.dp)) {
                val earned = deals.sumOf { it.profit }
                Tile(R.drawable.i_receipt_long, signedMoney(earned), "Sold", Modifier.weight(1f), scale(if (earned < 0) 0 else 100))
                Tile(R.drawable.i_groups, signedMoney(held), "Squad", Modifier.weight(1f), scale(if (held < 0) 0 else 100))
                Tile(R.drawable.i_swap_horiz, "${deals.size}", "Deals", Modifier.weight(1f))
            }
        }
        item { Heading("Sales", R.drawable.i_sell, "Selling price minus buying price, this season. Players from the draft had no price, so they are not counted. \"Squad\" is what the players you have now gained since you got them.") }
        if (deals.isEmpty()) item { Notice("No sales yet", R.drawable.i_receipt_long) }
        items(deals) { deal ->
            val player = snapshot.candidates.find { it.player.id == deal.player }
            Panel(Modifier.fillMaxWidth().padding(12.dp, 4.dp), player?.let { { onOpen(deal.player) } }) {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    if (player != null && roomy()) Photo(player.player, 44.dp)
                    Column(Modifier.weight(1f)) {
                        Text(player?.player?.name ?: "Left the league", style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        Text("${money(deal.bought)} → ${money(deal.sold)}", color = quiet)
                    }
                    Text(signedMoney(deal.profit), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, color = scale(if (deal.profit < 0) 0 else 100))
                }
            }
        }
    }
}

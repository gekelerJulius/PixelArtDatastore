package app.kickscout.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.ui.graphics.Color
import app.kickscout.R
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Rival
import app.kickscout.data.Snapshot
import java.util.Locale
import kotlin.math.abs

@Composable
internal fun League(model: ScoutViewModel, snapshot: Snapshot, matchday: Boolean, onMatchday: (Boolean) -> Unit) = Column {
    var squad by rememberSaveable { mutableStateOf(false) }
    if (!squad || matchday) Segments(listOf(R.drawable.i_emoji_events to "Season", R.drawable.i_sports_soccer to "Matchday"), if (matchday) 1 else 0, Modifier.padding(12.dp, 8.dp)) { onMatchday(it == 1) }
    val state = model.state
    if (matchday) {
        WatchMatchday(model)
        var open by rememberSaveable { mutableStateOf<String?>(null) }
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
            matchday(state.live, state.liveError, open, { open = if (open == it) null else it }, model::open)
        }
    } else Season(state.history, state.historyNote, snapshot, { squad = it }, model::open)
}

@Composable
private fun Season(history: LeagueHistory?, note: String?, snapshot: Snapshot, onSquad: (Boolean) -> Unit, onOpen: (String) -> Unit) {
    if (history == null) return Notice(note ?: "Not loaded yet", R.drawable.i_emoji_events)
    var chosen by rememberSaveable { mutableStateOf<String?>(null) }
    history.rivals.find { it.id == chosen }?.let { return Squad(it, snapshot, onOpen) { chosen = null; onSquad(false) } }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        itemsIndexed(history.rivals, key = { _, it -> it.id }) { i, rival ->
            Panel(Modifier.fillMaxWidth().padding(12.dp, 4.dp), { chosen = rival.id; onSquad(true) }) {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Place(i + 1)
                    Column(Modifier.weight(1f), Arrangement.spacedBy(5.dp)) {
                        Text(
                            if (rival.me) "${rival.name} (you)" else rival.name, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis,
                            fontWeight = FontWeight.Bold, color = if (rival.me) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
                        )
                        Facts(rival)
                    }
                    Text(String.format(Locale.US, "%,d", rival.points), style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                }
            }
        }
        item {
            val gap = history.rivals.find { it.me }?.let { snapshot.budget.budget - it.money }
            Row(Modifier.fillMaxWidth().padding(horizontal = 18.dp), Arrangement.spacedBy(14.dp), Alignment.CenterVertically) {
                Fact(R.drawable.i_groups, "Team", "Team value")
                Fact(R.drawable.i_account_balance_wallet, "Cash", "Estimated cash")
                Fact(R.drawable.i_gavel, "Usual bid", "Usual bid over market value")
                Info(
                    "These numbers",
                    "Cash is estimated from every purchase and sale this season. Bonuses are not visible." +
                        gap?.let { " For you the estimate is ${money(abs(it))} too ${if (it >= 0) "low" else "high"}, so expect something similar for the others." }.orEmpty() +
                        "\n\nThe usual bid is how far above market value a manager typically won his auctions.",
                )
            }
        }
    }
}

/** Gold, silver and bronze, then plain. */
@Composable
internal fun Place(place: Int) = Box(
    Modifier.size(42.dp).background(
        when (place) { 1 -> Color(0xFFD4A017); 2 -> Color(0xFF8E9AA3); 3 -> Color(0xFFA9683A); else -> MaterialTheme.colorScheme.surfaceContainerHighest }, CircleShape,
    ),
    Alignment.Center,
) { Text("$place", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, color = if (place <= 3) Color.Black else MaterialTheme.colorScheme.onSurface) }

@Composable
private fun Facts(rival: Rival) = FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
    Fact(R.drawable.i_groups, money(rival.teamValue), "Team value ${money(rival.teamValue)}")
    Fact(R.drawable.i_account_balance_wallet, money(rival.money), "Cash about ${money(rival.money)}")
    rival.medianPremium?.let {
        val text = String.format(Locale.US, "%+.0f%%", it)
        Fact(R.drawable.i_gavel, text, "Won ${rival.auctionsWon} auctions, typically at $text on market value")
    }
}

@Composable
private fun Squad(rival: Rival, snapshot: Snapshot, onOpen: (String) -> Unit, onBack: () -> Unit) {
    BackHandler(onBack = onBack)
    val players = snapshot.all.filter { it.player.id in rival.squad }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item {
            Row(Modifier.padding(4.dp, 4.dp, 16.dp, 8.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onBack) { Sym(R.drawable.i_arrow_back, "Back to the league", 26.dp) }
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(rival.name, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                    Facts(rival)
                }
            }
        }
        if (players.isEmpty()) item { Notice("Squad not visible", R.drawable.i_groups) }
        items(players, key = { it.player.id }) { PlayerRow(it) { onOpen(it.player.id) } }
    }
}

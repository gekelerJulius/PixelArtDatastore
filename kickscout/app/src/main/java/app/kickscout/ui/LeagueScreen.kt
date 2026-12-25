package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Rival
import app.kickscout.data.Snapshot
import java.util.Locale
import kotlin.math.abs

@Composable
internal fun League(model: ScoutViewModel, matchday: Boolean, onMatchday: (Boolean) -> Unit, onRival: (String) -> Unit) = Column {
    val state = model.state
    Segments(listOf(R.drawable.i_emoji_events to "Season", R.drawable.i_sports_soccer to "Matchday"), if (matchday) 1 else 0, Modifier.padding(vertical = 4.dp)) { onMatchday(it == 1) }
    if (matchday) {
        WatchMatchday(model)
        var open by rememberSaveable { mutableStateOf<String?>(null) }
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(top = 8.dp, bottom = 24.dp)) {
            // One banner is enough: without the league itself nothing is up to date.
            matchday(state.live, state.liveError.takeIf { state.error == null || state.live == null }, open, { open = if (open == it) null else it }, model::open)
        }
    } else Season(state.history, state.historyNote, onRival)
}

@Composable
private fun Season(history: LeagueHistory?, note: String?, onRival: (String) -> Unit) {
    if (history == null) return Notice(note ?: "Not loaded yet", R.drawable.i_emoji_events)
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(top = 8.dp, bottom = 24.dp)) {
        itemsIndexed(history.rivals, key = { _, it -> it.id }) { i, rival ->
            Slice(i, history.rivals.size, { onRival(rival.id) }, 60.dp) {
                Place(i + 1)
                Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
                    ManagerName(rival.name, rival.me)
                    Fact(R.drawable.i_groups, money(rival.teamValue), "Team value ${money(rival.teamValue)}")
                }
                Text(String.format(Locale.US, "%,d", rival.points), style = MaterialTheme.typography.titleLarge)
                if (roomy()) Sym(R.drawable.i_chevron_right, null, 20.dp, quiet)
            }
        }
    }
}

@Composable
internal fun ManagerName(name: String, me: Boolean) = Text(
    if (me) "$name (you)" else name, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis,
    color = if (me) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
)

/** Gold, silver and bronze, then plain. */
@Composable
internal fun Place(place: Int) = Box(
    Modifier.size(32.dp).background(
        when (place) { 1 -> Color(0xFFE9B93A); 2 -> Color(0xFFB4BEC7); 3 -> Color(0xFFCF9365); else -> MaterialTheme.colorScheme.surfaceContainerHigh }, CircleShape,
    ),
    Alignment.Center,
) { Text("$place", style = MaterialTheme.typography.titleSmall, color = if (place <= 3) Color(0xFF1B1503) else MaterialTheme.colorScheme.onSurface) }

/** One manager: his numbers and his players. */
@Composable
internal fun Squad(rival: Rival?, history: LeagueHistory?, snapshot: Snapshot, onOpen: (String) -> Unit) {
    if (rival == null) return Notice("Not loaded yet", R.drawable.i_groups)
    val players = snapshot.all.filter { it.player.id in rival.squad }
    val gap = history?.rivals?.find { it.me }?.let { snapshot.budget.budget - it.money }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(top = 8.dp, bottom = 24.dp)) {
        item {
            Stats(
                listOfNotNull(
                    Stat(String.format(Locale.US, "%,d", rival.points), "Points", R.drawable.i_star),
                    Stat(money(rival.teamValue), "Team", R.drawable.i_groups),
                    Stat(money(rival.money), "Est. cash", R.drawable.i_account_balance_wallet),
                    rival.medianPremium?.let { Stat(String.format(Locale.US, "%+.0f%%", it).replace('-', '−'), "Usual bid", R.drawable.i_gavel) },
                ),
            )
        }
        item {
            Heading(
                "Squad",
                "Cash is estimated from every purchase and sale this season. Bonuses are not visible." +
                    gap?.let { " For you the estimate is ${money(abs(it))} too ${if (it >= 0) "low" else "high"}, so expect something similar for the others." }.orEmpty() +
                    "\n\nThe usual bid is how far above market value a manager typically won auctions" + (if (rival.auctionsWon > 0) ", here from ${rival.auctionsWon} of them." else "."),
            )
        }
        if (players.isEmpty()) item { Notice("Squad not visible", R.drawable.i_groups) }
        players(players, onOpen = onOpen)
    }
}

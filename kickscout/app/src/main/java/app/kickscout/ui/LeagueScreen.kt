package app.kickscout.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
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
    if (!squad || matchday) SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(16.dp, 12.dp, 16.dp, 4.dp)) {
        listOf("Season", "Matchday").forEachIndexed { i, label ->
            SegmentedButton(matchday == (i == 1), { onMatchday(i == 1) }, SegmentedButtonDefaults.itemShape(i, 2), icon = {}) { Text(label, maxLines = 1) }
        }
    }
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
    if (history == null) return Notice(note ?: "No transfer history yet.")
    var chosen by rememberSaveable { mutableStateOf<String?>(null) }
    history.rivals.find { it.id == chosen }?.let { return Squad(it, snapshot, onOpen) { chosen = null; onSquad(false) } }
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        itemsIndexed(history.rivals, key = { _, it -> it.id }) { i, rival ->
            Row(
                Modifier.fillMaxWidth().clickable { chosen = rival.id; onSquad(true) }.padding(16.dp, 12.dp),
                Arrangement.spacedBy(14.dp), Alignment.CenterVertically,
            ) {
                Text("${i + 1}", style = MaterialTheme.typography.titleLarge, color = quiet)
                Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
                    Row {
                        Text(
                            if (rival.me) "${rival.name} (you)" else rival.name, Modifier.weight(1f),
                            style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis,
                            fontWeight = if (rival.me) FontWeight.Bold else null,
                        )
                        Text(String.format(Locale.US, "%,d pts", rival.points), style = MaterialTheme.typography.titleMedium)
                    }
                    Text(
                        "Team ${money(rival.teamValue)} · cash about ${money(rival.money)}", color = quiet, style = MaterialTheme.typography.bodyMedium,
                    )
                    habit(rival)?.let { Text(it, color = quiet, style = MaterialTheme.typography.bodyMedium) }
                }
            }
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        }
        item {
            val gap = history.rivals.find { it.me }?.let { snapshot.budget.budget - it.money }
            Text(
                "Cash is estimated from every purchase and sale this season. Bonuses are not visible." +
                    gap?.let { " For you the estimate is ${money(abs(it))} too ${if (it >= 0) "low" else "high"}, so expect something similar for the others." }.orEmpty(),
                Modifier.padding(16.dp), color = quiet, style = MaterialTheme.typography.bodySmall,
            )
        }
    }
}

private fun habit(rival: Rival) = rival.medianPremium?.let {
    "Won ${rival.auctionsWon} auctions, typically at ${String.format(Locale.US, "%+.0f%%", it)} on market value"
}

@Composable
private fun Squad(rival: Rival, snapshot: Snapshot, onOpen: (String) -> Unit, onBack: () -> Unit) {
    BackHandler(onBack = onBack)
    val players = snapshot.all.filter { it.player.id in rival.squad }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item {
            Row(Modifier.padding(4.dp, 8.dp, 16.dp, 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back to the league") }
                Column {
                    Text(rival.name, style = MaterialTheme.typography.titleLarge)
                    Text(
                        listOfNotNull("Cash about ${money(rival.money)}", habit(rival)).joinToString(". "),
                        color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
        }
        if (players.isEmpty()) item { Notice("Kickbase did not show this squad.") }
        items(players, key = { it.player.id }) {
            PlayerRow(it) { onOpen(it.player.id) }
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        }
    }
}

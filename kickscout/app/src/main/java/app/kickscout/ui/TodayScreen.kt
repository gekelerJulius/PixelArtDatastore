package app.kickscout.ui

import android.Manifest
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.DateRange
import androidx.compose.material.icons.filled.MailOutline
import androidx.compose.material.icons.filled.ShoppingCart
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import app.kickscout.data.Idea
import app.kickscout.data.Snapshot
import app.kickscout.data.Task
import app.kickscout.data.TaskKind
import app.kickscout.data.ideas
import app.kickscout.data.running
import app.kickscout.data.tasks
import app.kickscout.score.ValueModel
import java.time.Duration

/** Where the app opens: what needs doing, and the few best moves. */
@Composable
internal fun Today(state: UiState, snapshot: Snapshot, onOpen: (String) -> Unit, onTab: (Tab) -> Unit, onMatchday: () -> Unit, onCheck: () -> Unit, onAlerts: (Boolean) -> Unit) {
    var record by rememberSaveable { mutableStateOf(false) }
    if (record) return TrackRecord(state, onCheck) { record = false }
    val model = state.history?.model
    val tasks = remember(snapshot, model) { snapshot.tasks(model, clock.instant(), ::money) }
    // Only where four out of five outcomes point the same way.
    val movers = remember(snapshot, state.forecasts) {
        val known = snapshot.candidates.mapNotNull { c -> state.forecasts[c.player.id]?.let { c to it } }
        known.filter { it.first.owned != null && it.second.high < 0 }.sortedBy { it.second.change }.take(3) +
            known.filter { it.first.owned == null && it.first.listing != null && it.second.low > 0 }.sortedByDescending { it.second.change }.take(3)
    }
    val ideas = remember(snapshot, model) { snapshot.ideas(model) }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item { Overview(snapshot) }
        snapshot.running(clock.instant())?.let { day ->
            item { LinkCard("Matchday $day is on", "Your points, the league's live table and who still has to play", onMatchday) }
        }
        item { Heading("To do") }
        if (tasks.isEmpty()) item {
            Text("Nothing needs you right now.", Modifier.padding(horizontal = 16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        items(tasks, key = { it.key }) { task ->
            TaskCard(task) { task.player?.let(onOpen) ?: onTab(if (task.kind == TaskKind.LINEUP) Tab.TEAM else Tab.MARKET) }
        }
        if (ideas.isNotEmpty()) {
            item { Heading("Transfers that improve your eleven") }
            items(ideas, key = { "idea ${it.buy.player.id}" }) { idea -> IdeaCard(idea) { onOpen(idea.buy.player.id) } }
        }
        item { Heading("Hottest on the market", "See all") { onTab(Tab.MARKET) } }
        items(snapshot.buy.take(3), key = { "buy ${it.player.id}" }) { PlayerRow(it, model = model) { onOpen(it.player.id) } }
        item { Heading("First to sell", "See all") { onTab(Tab.TEAM) } }
        items(snapshot.sell.take(2), key = { "sell ${it.player.id}" }) { PlayerRow(it, selling = true) { onOpen(it.player.id) } }
        if (movers.isNotEmpty()) {
            item { Heading("Values likely to move in ${ValueModel.HORIZON} evenings") }
            items(movers, key = { "value ${it.first.player.id}" }) { (candidate, forecast) -> ForecastRow(candidate, forecast) { onOpen(candidate.player.id) } }
        }
        item { Heading("Behind the numbers") }
        item {
            LinkCard(
                "How good are the numbers?",
                when {
                    state.learning != null -> "Checking against past matchdays…"
                    state.learned == null -> "Check the score against past matchdays and unlock value forecasts"
                    state.learned.score?.adopted == true -> "The score uses weights learned from past matchdays"
                    else -> "Checked against past matchdays"
                },
            ) { record = true }
        }
        item { Alerts(state.alerts, onAlerts) }
    }
}

@Composable
private fun Overview(snapshot: Snapshot) = FlowRow(
    Modifier.fillMaxWidth().padding(16.dp, 16.dp, 16.dp, 0.dp), Arrangement.spacedBy(28.dp), Arrangement.spacedBy(8.dp),
) {
    @Composable fun figure(label: String, value: String) = Column {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
    }
    figure("Team value", money(snapshot.sell.sumOf { it.player.marketValue }))
    figure("Last day", signedMoney(snapshot.sell.sumOf { it.player.dayChange ?: 0 }))
    snapshot.matchday?.let {
        val left = Duration.between(clock.instant(), it.kickoff)
        if (!left.isNegative) figure("Matchday ${it.day} in", span(left))
    }
}

@Composable
private fun LinkCard(title: String, text: String, onClick: () -> Unit) = Card(
    Modifier.fillMaxWidth().padding(16.dp, 8.dp).clickable(onClick = onClick), colors = CardDefaults.cardColors(MaterialTheme.colorScheme.surfaceContainerHigh),
) {
    Row(Modifier.padding(14.dp), Arrangement.spacedBy(14.dp), Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(title, fontWeight = FontWeight.Medium)
            Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun TaskCard(task: Task, onClick: () -> Unit) {
    val serious = task.kind == TaskKind.MONEY
    Card(
        Modifier.fillMaxWidth().padding(16.dp, 4.dp).clickable(onClick = onClick),
        colors = CardDefaults.cardColors(MaterialTheme.colorScheme.surfaceContainerHigh),
    ) {
        Row(Modifier.padding(14.dp), Arrangement.spacedBy(14.dp), Alignment.CenterVertically) {
            Icon(
                when (task.kind) {
                    TaskKind.OFFER -> Icons.Default.MailOutline
                    TaskKind.MONEY -> Icons.Default.Warning
                    TaskKind.LINEUP -> Icons.Default.DateRange
                    TaskKind.BID, TaskKind.LISTED -> Icons.Default.ShoppingCart
                },
                null, tint = if (serious) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
            )
            Column(Modifier.weight(1f)) {
                Text(task.title, fontWeight = FontWeight.Medium)
                Text(task.text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun IdeaCard(idea: Idea, onClick: () -> Unit) = Card(
    Modifier.fillMaxWidth().padding(16.dp, 4.dp).clickable(onClick = onClick),
    colors = CardDefaults.cardColors(MaterialTheme.colorScheme.surfaceContainerHigh),
) {
    Row(Modifier.padding(14.dp), Arrangement.spacedBy(14.dp), Alignment.CenterVertically) {
        if (roomy()) Photo(idea.buy.player, 46.dp)
        Column(Modifier.weight(1f)) {
            Text("Buy ${idea.buy.player.name}", fontWeight = FontWeight.Medium)
            Text(
                "for about ${money(idea.price)}" + idea.sell?.let { ", after selling ${it.player.name} for ${money(it.player.marketValue)}" }.orEmpty(),
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Column(horizontalAlignment = Alignment.End) {
            Text("+${idea.gain}", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
            Text("pts/match", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun Alerts(on: Boolean, onChange: (Boolean) -> Unit) {
    // Android 13 asks the user; without a yes the check would run and never be heard.
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted -> onChange(granted) }
    Row(Modifier.fillMaxWidth().padding(16.dp, 24.dp, 16.dp, 0.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f).padding(end = 16.dp)) {
            Text("Alerts", style = MaterialTheme.typography.titleMedium)
            Text(
                "Checks about every two hours for offers, for top and watchlist players on the market, and for line-up or budget trouble the day before kick-off.",
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Switch(on, { if (it && Build.VERSION.SDK_INT >= 33) permission.launch(Manifest.permission.POST_NOTIFICATIONS) else onChange(it) })
    }
}

package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.R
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
internal fun Today(state: UiState, snapshot: Snapshot, onOpen: (String) -> Unit, onTab: (Tab) -> Unit, onPage: (Page) -> Unit, onMatchday: () -> Unit) {
    val model = state.history?.model
    val tasks = remember(snapshot, model) { snapshot.tasks(model, clock.instant(), ::money) }
    val ideas = remember(snapshot, model) { snapshot.ideas(model) }
    // Only where four out of five outcomes point the same way.
    val movers = remember(snapshot, state.forecasts) {
        val known = snapshot.candidates.mapNotNull { c -> state.forecasts[c.player.id]?.let { c to it } }
        known.filter { it.first.owned != null && it.second.high < 0 }.sortedBy { it.second.change }.take(3) +
            known.filter { it.first.owned == null && it.first.listing != null && it.second.low > 0 }.sortedByDescending { it.second.change }.take(3)
    }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item { Overview(snapshot) }
        item {
            val live = snapshot.running(clock.instant()) != null
            Row(Modifier.fillMaxWidth().padding(12.dp, 8.dp, 12.dp, 0.dp), Arrangement.spacedBy(8.dp)) {
                Shortcut(R.drawable.i_sports_soccer, "Live", Modifier.weight(1f), live, onMatchday)
                Shortcut(R.drawable.i_balance, "Compare", Modifier.weight(1f)) { onPage(Page.COMPARE) }
                Shortcut(R.drawable.i_receipt_long, "Profit", Modifier.weight(1f)) { onPage(Page.DEALS) }
                Shortcut(R.drawable.i_insights, "Check", Modifier.weight(1f)) { onPage(Page.CHECK) }
            }
        }
        item { Heading("To do", R.drawable.i_event_available) }
        if (tasks.isEmpty()) item { Box(Modifier.padding(horizontal = 18.dp)) { Verdict(true, "All done") } }
        items(tasks, key = { it.key }) { task ->
            TaskCard(task) { task.player?.let(onOpen) ?: onTab(if (task.kind == TaskKind.LINEUP) Tab.TEAM else Tab.MARKET) }
        }
        if (ideas.isNotEmpty()) {
            item {
                Heading(
                    "Best transfers", R.drawable.i_auto_awesome,
                    "Ranked by the points per match they add to your best eleven over the next five matches. The price is a bid with an 80% chance to win, or the asking price. If you cannot pay for it, the card shows whom to sell first.",
                )
            }
            item {
                LazyRow(contentPadding = PaddingValues(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    items(ideas, key = { it.buy.player.id }) { idea -> IdeaCard(idea) { onOpen(idea.buy.player.id) } }
                }
            }
        }
        item { Heading("Hot", R.drawable.i_whatshot) { onTab(Tab.MARKET) } }
        items(snapshot.buy.take(3), key = { "buy ${it.player.id}" }) { PlayerRow(it, model = model) { onOpen(it.player.id) } }
        item { Heading("Sell", R.drawable.i_sell) { onTab(Tab.TEAM) } }
        items(snapshot.sell.take(2), key = { "sell ${it.player.id}" }) { PlayerRow(it, selling = true) { onOpen(it.player.id) } }
        if (movers.isNotEmpty()) {
            item { Heading("Value moves", R.drawable.i_insights, "Expected change over the next ${ValueModel.HORIZON} evenings. Only players whose direction is fairly certain are listed.") }
            items(movers, key = { "value ${it.first.player.id}" }) { (candidate, forecast) -> ForecastRow(candidate, forecast) { onOpen(candidate.player.id) } }
        }
    }
}

@Composable
private fun Overview(snapshot: Snapshot) {
    val day = snapshot.sell.sumOf { it.player.dayChange ?: 0 }
    val left = snapshot.matchday?.let { Duration.between(clock.instant(), it.kickoff) }?.takeIf { !it.isNegative }
    Row(Modifier.fillMaxWidth().padding(12.dp, 12.dp, 12.dp, 0.dp), Arrangement.spacedBy(8.dp)) {
        Tile(R.drawable.i_groups, money(snapshot.sell.sumOf { it.player.marketValue }), "Squad", Modifier.weight(1f))
        Tile(if (day < 0) R.drawable.i_trending_down else R.drawable.i_trending_up, signedMoney(day), "Today", Modifier.weight(1f), scale(if (day < 0) 0 else 100))
        if (left != null) Tile(R.drawable.i_stadium, if (left.toHours() >= 48) "${left.toDays()}d" else span(left), "Day ${snapshot.matchday.day}", Modifier.weight(1f))
    }
}

@Composable
private fun Shortcut(icon: Int, label: String, modifier: Modifier, on: Boolean = false, onClick: () -> Unit) {
    val ink = if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSecondaryContainer
    Column(
        modifier.clip(RoundedCornerShape(18.dp)).background(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondaryContainer)
            .clickable(role = Role.Button, onClick = onClick).padding(4.dp, 12.dp),
        Arrangement.spacedBy(4.dp), Alignment.CenterHorizontally,
    ) {
        Sym(icon, if (roomy()) null else label, 28.dp, ink)
        if (roomy()) Text(label, color = ink, style = MaterialTheme.typography.labelLarge, maxLines = 1)
    }
}

@Composable
private fun TaskCard(task: Task, onClick: () -> Unit) {
    val serious = task.kind == TaskKind.MONEY
    val colour = if (serious) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary
    Panel(Modifier.fillMaxWidth().padding(12.dp, 4.dp), onClick) {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(46.dp).background(colour.copy(alpha = 0.18f), CircleShape), Alignment.Center) {
                Sym(
                    when (task.kind) {
                        TaskKind.OFFER -> R.drawable.i_mail
                        TaskKind.MONEY -> R.drawable.i_warning
                        TaskKind.LINEUP -> R.drawable.i_groups
                        TaskKind.BID, TaskKind.LISTED -> R.drawable.i_gavel
                    },
                    null, 24.dp, colour,
                )
            }
            Column(Modifier.weight(1f)) {
                Text(task.title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                Text(task.text, style = MaterialTheme.typography.bodyMedium, color = quiet)
            }
            Sym(R.drawable.i_chevron_right, null, 26.dp, quiet)
        }
    }
}

@Composable
private fun IdeaCard(idea: Idea, onClick: () -> Unit) = Panel(Modifier.width(190.dp), onClick) {
    Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(8.dp), Alignment.CenterHorizontally) {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Face(idea.buy, 60.dp)
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("+${idea.gain}", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
                Text("pts/match", style = MaterialTheme.typography.labelMedium, color = quiet)
            }
        }
        Text(idea.buy.player.name, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
        Fact(R.drawable.i_add_shopping_cart, money(idea.price), "Buy for about ${money(idea.price)}", MaterialTheme.colorScheme.onSurface, MaterialTheme.typography.titleSmall)
        idea.sell?.let {
            val name = it.player.name.substringAfterLast(' ')
            Fact(R.drawable.i_sell, "$name ${money(it.player.marketValue)}", "First sell ${it.player.name} for ${money(it.player.marketValue)}")
        }
    }
}

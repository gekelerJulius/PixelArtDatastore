package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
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
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kickscout.R
import app.kickscout.data.Idea
import app.kickscout.data.Rival
import app.kickscout.data.Snapshot
import app.kickscout.data.Task
import app.kickscout.data.TaskKind
import app.kickscout.data.gain
import app.kickscout.data.ideas
import app.kickscout.data.running
import app.kickscout.data.tasks
import app.kickscout.score.ValueModel
import java.time.Duration
import kotlin.math.abs

/** Where the app opens: how things stand, what needs doing, and the few best moves. */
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
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(top = 8.dp, bottom = 24.dp)) {
        item { Overview(snapshot, state.history?.rivals.orEmpty()) }
        item {
            val live = snapshot.running(clock.instant()) != null
            Row(Modifier.fillMaxWidth().padding(EDGE, 12.dp, EDGE, 0.dp), Arrangement.spacedBy(12.dp)) {
                Shortcut(R.drawable.i_sports_soccer, "Live", Modifier.weight(1f), live, onMatchday)
                Shortcut(R.drawable.i_balance, "Compare", Modifier.weight(1f)) { onPage(Page.COMPARE) }
                Shortcut(R.drawable.i_receipt_long, "Profit", Modifier.weight(1f)) { onPage(Page.DEALS) }
            }
        }
        if (tasks.isNotEmpty()) item { Heading("To do") }
        itemsIndexed(tasks, key = { _, it -> it.key }) { i, task ->
            TaskRow(task, i, tasks.size) { task.player?.let(onOpen) ?: onTab(if (task.kind == TaskKind.LINEUP) Tab.TEAM else Tab.MARKET) }
        }
        if (ideas.isNotEmpty()) {
            item {
                Heading(
                    "Best transfers",
                    "Ranked by the points per match they add to your best eleven over the next five matches.\n\nThe price is a bid with an 80% chance to win, or the asking price. If you cannot pay for it, the card shows whom to sell first.",
                )
            }
            item {
                LazyRow(contentPadding = PaddingValues(horizontal = EDGE), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    items(ideas, key = { it.buy.player.id }) { idea -> IdeaCard(idea) { onOpen(idea.buy.player.id) } }
                }
            }
        }
        item { Heading("Top picks") { onTab(Tab.MARKET) } }
        players(snapshot.buy.take(3), "buy ", onOpen = onOpen)
        item { Heading("Consider selling") { onTab(Tab.TEAM) } }
        players(snapshot.sell.take(3), "sell ", selling = true, onOpen = onOpen)
        if (movers.isNotEmpty()) {
            item { Heading("Value moves", "Expected change over the next ${ValueModel.HORIZON} evenings. Only players whose direction is fairly certain are listed.") }
            itemsIndexed(movers, key = { _, it -> "value ${it.first.player.id}" }) { i, (candidate, forecast) ->
                ForecastRow(candidate, forecast, i, movers.size) { onOpen(candidate.player.id) }
            }
        }
    }
}

/** The one coloured card of the app: what the squad is worth, and what comes next. */
@Composable
private fun Overview(snapshot: Snapshot, rivals: List<Rival>) {
    val day = snapshot.sell.sumOf { it.player.dayChange ?: 0 }
    val left = snapshot.matchday?.let { Duration.between(clock.instant(), it.kickoff) }?.takeIf { !it.isNegative }
    val faint = Color.White.copy(alpha = 0.78f)
    Column(Modifier.padding(horizontal = EDGE).fillMaxWidth().clip(RoundedCornerShape(24.dp)).background(PITCH).padding(20.dp, 20.dp, 20.dp, 10.dp)) {
        Text("Squad value", color = faint, style = MaterialTheme.typography.labelLarge)
        FlowRow(Modifier.padding(top = 2.dp), Arrangement.spacedBy(12.dp), itemVerticalAlignment = Alignment.CenterVertically) {
            Text(money(snapshot.sell.sumOf { it.player.marketValue }), color = Color.White, style = MaterialTheme.typography.displaySmall, maxLines = 1)
            Row(
                Modifier.clip(CircleShape).background(Color.White.copy(alpha = 0.16f)).padding(10.dp, 5.dp).clearAndSetSemantics { contentDescription = "${signedMoney(day)} today" },
                Arrangement.spacedBy(4.dp), Alignment.CenterVertically,
            ) {
                Sym(if (day < 0) R.drawable.i_trending_down else R.drawable.i_trending_up, null, 16.dp, Color.White)
                Text(money(abs(day)), color = Color.White, style = MaterialTheme.typography.labelLarge)
            }
        }
        HorizontalDivider(Modifier.padding(top = 16.dp, bottom = 2.dp), color = Color.White.copy(alpha = 0.16f))
        Figures(
            listOfNotNull(
                snapshot.budget.afterBids?.takeIf { it != snapshot.budget.budget }?.let { Stat(money(it), "After bids") },
                rivals.indexOfFirst { it.me }.takeIf { it >= 0 }?.let { Stat("${it + 1} of ${rivals.size}", "Place") },
                left?.let { Stat(if (it.toHours() >= 48) "${it.toDays()}d" else span(it), "To matchday ${snapshot.matchday.day}") },
            ),
            Color.White, faint,
        )
    }
}

@Composable
private fun Shortcut(icon: Int, label: String, modifier: Modifier, on: Boolean = false, onClick: () -> Unit) = Column(
    modifier.clip(MaterialTheme.shapes.large).background(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceContainer)
        .clickable(role = Role.Button, onClick = onClick).padding(4.dp, 14.dp),
    Arrangement.spacedBy(6.dp), Alignment.CenterHorizontally,
) {
    Sym(icon, null, 24.dp, if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.primary)
    BasicText(
        label, style = MaterialTheme.typography.labelLarge.copy(if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface), maxLines = 1,
        autoSize = TextAutoSize.StepBased(8.sp, MaterialTheme.typography.labelLarge.fontSize, 0.5.sp),
    )
}

@Composable
private fun TaskRow(task: Task, i: Int, n: Int, onClick: () -> Unit) = Slice(i, n, onClick, 68.dp) {
    Badge(
        when (task.kind) {
            TaskKind.OFFER -> R.drawable.i_mail
            TaskKind.MONEY -> R.drawable.i_warning
            TaskKind.LINEUP -> R.drawable.i_groups
            TaskKind.BID, TaskKind.LISTED -> R.drawable.i_gavel
        },
        if (task.kind == TaskKind.MONEY) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
    )
    Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
        Text(task.title, style = MaterialTheme.typography.titleMedium)
        Text(task.text, color = quiet)
    }
    Sym(R.drawable.i_chevron_right, null, 22.dp, quiet)
}

@Composable
private fun IdeaCard(idea: Idea, onClick: () -> Unit) = Panel(Modifier.width(212.dp), onClick) {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        Face(idea.buy, 48.dp)
        Column {
            Text("+${idea.gain}", style = MaterialTheme.typography.headlineMedium, color = MaterialTheme.colorScheme.primary)
            Text("points a match", style = MaterialTheme.typography.labelMedium, color = quiet, maxLines = 1)
        }
    }
    Text(idea.buy.player.name, Modifier.padding(top = 12.dp, bottom = 6.dp), style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Fact(R.drawable.i_gavel, money(idea.price), "Buy for about ${money(idea.price)}", MaterialTheme.colorScheme.onSurface, MaterialTheme.typography.labelLarge)
        // Kept when there is nobody to sell, so that all cards are equally high.
        val sell = idea.sell
        if (sell == null) Text(" ") else Fact(
            R.drawable.i_sell, "${sell.player.name.substringAfterLast(' ')} ${money(sell.player.marketValue)}", "First sell ${sell.player.name} for ${money(sell.player.marketValue)}",
        )
    }
}

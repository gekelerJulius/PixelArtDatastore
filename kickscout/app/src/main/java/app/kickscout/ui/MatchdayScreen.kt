package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import app.kickscout.R
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import app.kickscout.data.Live
import app.kickscout.data.LiveManager
import app.kickscout.data.LiveMatch
import app.kickscout.data.Phase
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlinx.coroutines.delay

private val KICKOFF = DateTimeFormatter.ofPattern("EEE HH:mm", Locale.ENGLISH)

/** Asks again every minute, but only while the page is on screen and a match is on. */
@Composable
internal fun WatchMatchday(model: ScoutViewModel) {
    val owner = LocalLifecycleOwner.current
    LaunchedEffect(model, owner, model.state.league?.id) {
        owner.repeatOnLifecycle(Lifecycle.State.RESUMED) {
            do {
                model.readLive()
                delay(60_000)
            } while (model.state.live?.running != false)
        }
    }
}

internal fun LazyListScope.matchday(live: Live?, error: String?, open: String?, onManager: (String) -> Unit, onPlayer: (String) -> Unit) {
    if (error != null) item { Notice(if (live == null) error else "Not up to date: $error", R.drawable.i_warning, MaterialTheme.colorScheme.error) }
    if (live == null) {
        if (error == null) item { Notice("Loading…", R.drawable.i_sports_soccer) }
        return
    }
    item {
        Column(Modifier.padding(16.dp, 12.dp), Arrangement.spacedBy(8.dp)) {
            Text(
                "Matchday ${live.day}" + if (live.running) " · live" else "", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold,
                color = if (live.running) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
            )
            Row(Modifier.horizontalScroll(rememberScrollState()), Arrangement.spacedBy(8.dp)) {
                live.matches.forEach { Match(it) }
            }
        }
    }
    val season = live.managers.sortedByDescending { it.seasonPoints }.map { it.id }
    itemsIndexed(live.managers, key = { _, it -> "live ${it.id}" }) { i, manager ->
        Panel(Modifier.fillMaxWidth().padding(12.dp, 4.dp), { onManager(manager.id) }) {
            Manager(i + 1, season.indexOf(manager.id) + 1, manager)
            if (open == manager.id) Players(manager, onPlayer)
        }
    }
}

@Composable
private fun Match(match: LiveMatch) = Column(
    Modifier.clip(RoundedCornerShape(16.dp)).background(if (match.phase == Phase.RUNNING) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainer).padding(14.dp, 10.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
) {
    val on = match.phase == Phase.RUNNING
    val goals = if (match.phase == Phase.UPCOMING || match.homeGoals == null) "–" else "${match.homeGoals}:${match.awayGoals ?: 0}"
    Text("${match.home} $goals ${match.away}", style = MaterialTheme.typography.titleSmall, fontWeight = if (on) FontWeight.Bold else null)
    Text(
        when (match.phase) {
            Phase.RUNNING -> match.minute?.let { "${it.trimEnd('\'')}'" } ?: "running"
            Phase.FINISHED -> "finished"
            Phase.POSTPONED -> "postponed"
            Phase.UPCOMING -> match.kickoff?.atZone(ZoneId.systemDefault())?.format(KICKOFF).orEmpty()
        },
        style = MaterialTheme.typography.bodySmall,
        color = if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@Composable
private fun Manager(place: Int, seasonPlace: Int, manager: LiveManager) {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        Place(place)
        Column(Modifier.weight(1f), Arrangement.spacedBy(5.dp)) {
            Text(
                if (manager.me) "${manager.name} (you)" else manager.name, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis,
                fontWeight = FontWeight.Bold, color = if (manager.me) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
            )
            FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                if (manager.blocked) Fact(R.drawable.i_block, "no points", "Gets no points this matchday", MaterialTheme.colorScheme.error)
                if (manager.playing > 0) Fact(R.drawable.i_sports_soccer, "${manager.playing}", "${manager.playing} playing now", MaterialTheme.colorScheme.primary)
                if (manager.toPlay > 0) Fact(R.drawable.i_schedule, "${manager.toPlay}", "${manager.toPlay} still to play")
                val total = String.format(Locale.US, "%,d", manager.seasonPoints)
                Fact(R.drawable.i_emoji_events, "$seasonPlace. · $total", "Place $seasonPlace in the season with $total points")
            }
        }
        Text("${manager.points}", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun ColumnScope.Players(manager: LiveManager, onPlayer: (String) -> Unit) {
    if (manager.players.isEmpty()) Text("Line-up not visible", Modifier.padding(top = 10.dp), color = quiet)
    manager.players.sortedWith(compareBy({ it.phase == Phase.UPCOMING }, { -it.points })).forEach { player ->
        Row(Modifier.fillMaxWidth().clickable { onPlayer(player.id) }.padding(4.dp, 9.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
            when (player.phase) {
                Phase.RUNNING -> Sym(R.drawable.i_sports_soccer, "Playing", 20.dp, MaterialTheme.colorScheme.primary)
                Phase.UPCOMING -> Sym(R.drawable.i_schedule, "Still to play", 20.dp, quiet)
                else -> Sym(R.drawable.i_check, "Finished", 20.dp, quiet)
            }
            Text(player.name, Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (player.captain) Fact(R.drawable.i_star, "×2", "Captain, counts twice", MaterialTheme.colorScheme.primary)
            Text(if (player.phase == Phase.UPCOMING) "–" else "${player.points}", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        }
    }
}

package app.kickscout.ui

import androidx.compose.foundation.clickable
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
import androidx.compose.material3.HorizontalDivider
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
    if (error != null) item { Notice(if (live == null) error else "Not up to date: $error", MaterialTheme.colorScheme.error) }
    if (live == null) {
        if (error == null) item { Notice("Reading the matchday…") }
        return
    }
    item {
        Column(Modifier.padding(16.dp, 12.dp), Arrangement.spacedBy(8.dp)) {
            Text("Matchday ${live.day}" + if (live.running) " · live" else "", style = MaterialTheme.typography.titleMedium)
            Row(Modifier.horizontalScroll(rememberScrollState()), Arrangement.spacedBy(20.dp)) {
                live.matches.forEach { Match(it) }
            }
            if (!live.started) Text(
                "Points appear once the first match has begun.", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium,
            )
        }
    }
    val season = live.managers.sortedByDescending { it.seasonPoints }.map { it.id }
    itemsIndexed(live.managers, key = { _, it -> "live ${it.id}" }) { i, manager ->
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        Column(Modifier.fillMaxWidth().clickable { onManager(manager.id) }.padding(16.dp, 12.dp), Arrangement.spacedBy(2.dp)) {
            Manager(i + 1, season.indexOf(manager.id) + 1, manager)
            if (open == manager.id) Players(manager, onPlayer)
        }
    }
}

@Composable
private fun Match(match: LiveMatch) = Column {
    val on = match.phase == Phase.RUNNING
    val goals = if (match.phase == Phase.UPCOMING || match.homeGoals == null) "–" else "${match.homeGoals}:${match.awayGoals ?: 0}"
    Text("${match.home} $goals ${match.away}", fontWeight = if (on) FontWeight.Bold else null)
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
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
        Text("$place", style = MaterialTheme.typography.titleLarge, color = quiet)
        Column(Modifier.weight(1f)) {
            Text(
                if (manager.me) "${manager.name} (you)" else manager.name, style = MaterialTheme.typography.titleMedium,
                maxLines = 1, overflow = TextOverflow.Ellipsis, fontWeight = if (manager.me) FontWeight.Bold else null,
            )
            Text(
                listOfNotNull(
                    if (manager.blocked) "gets no points this matchday" else null,
                    if (manager.players.isEmpty()) "line-up not visible" else null,
                    if (manager.playing > 0) "${manager.playing} playing now" else null,
                    if (manager.toPlay > 0) "${manager.toPlay} still to play" else null,
                    "#$seasonPlace in the season, ${String.format(Locale.US, "%,d", manager.seasonPoints)} pts",
                ).joinToString(" · "),
                color = quiet, style = MaterialTheme.typography.bodyMedium,
            )
        }
        Text("${manager.points}", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun ColumnScope.Players(manager: LiveManager, onPlayer: (String) -> Unit) {
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    manager.players.sortedWith(compareBy({ it.phase == Phase.UPCOMING }, { -it.points })).forEach { player ->
        Row(Modifier.fillMaxWidth().clickable { onPlayer(player.id) }.padding(start = 28.dp, top = 6.dp, bottom = 6.dp), Arrangement.spacedBy(8.dp)) {
            Text(player.name + if (player.captain) " (captain, counts twice)" else "", Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (player.phase == Phase.RUNNING) Text("playing", color = MaterialTheme.colorScheme.primary)
            Text(if (player.phase == Phase.UPCOMING) "to play" else "${player.points}", color = if (player.phase == Phase.UPCOMING) quiet else MaterialTheme.colorScheme.onSurface)
        }
    }
}

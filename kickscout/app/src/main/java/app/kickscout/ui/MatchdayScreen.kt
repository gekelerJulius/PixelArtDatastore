package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import app.kickscout.R
import app.kickscout.data.Live
import app.kickscout.data.LiveManager
import app.kickscout.data.LiveMatch
import app.kickscout.data.Phase
import app.kickscout.data.running
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.min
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
    if (error != null) item { if (live == null) Notice(error, R.drawable.i_warning) else Problem("Not up to date: $error", Modifier.padding(EDGE, 0.dp, EDGE, 8.dp)) }
    if (live == null) {
        if (error == null) item { Skeleton() }
        return
    }
    item {
        LazyRow(contentPadding = PaddingValues(horizontal = EDGE), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            items(live.matches) { Match(it) }
        }
    }
    item {
        Row(Modifier.padding(EDGE + 4.dp, 20.dp, EDGE, 12.dp), Arrangement.spacedBy(10.dp), Alignment.CenterVertically) {
            Text("Matchday ${live.day}", style = MaterialTheme.typography.titleLarge)
            if (live.running) Text(
                "LIVE", Modifier.clip(CircleShape).background(MaterialTheme.colorScheme.primary).padding(9.dp, 3.dp),
                color = MaterialTheme.colorScheme.onPrimary, style = MaterialTheme.typography.labelSmall,
            )
        }
    }
    val season = live.managers.sortedByDescending { it.seasonPoints }.map { it.id }
    itemsIndexed(live.managers, key = { _, it -> "live ${it.id}" }) { i, manager ->
        val shown = open == manager.id
        Column {
            Slice(i, if (shown && i == live.managers.lastIndex) i + 2 else live.managers.size, { onManager(manager.id) }, 60.dp) {
                Place(i + 1)
                Column(Modifier.weight(1f), Arrangement.spacedBy(3.dp)) {
                    ManagerName(manager.name, manager.me)
                    State(manager, season.indexOf(manager.id) + 1)
                }
                Text("${manager.points}", style = MaterialTheme.typography.titleLarge)
                Sym(if (shown) R.drawable.i_arrow_drop_up else R.drawable.i_arrow_drop_down, if (shown) "Hide players" else "Show players", 22.dp, quiet)
            }
            if (shown) Players(manager, i == live.managers.lastIndex, onPlayer)
        }
    }
}

@Composable
private fun Match(match: LiveMatch) = Column(
    Modifier.widthIn(min = 118.dp).clip(RoundedCornerShape(16.dp)).background(MaterialTheme.colorScheme.surfaceContainer).padding(12.dp, 12.dp),
    Arrangement.spacedBy(4.dp), Alignment.CenterHorizontally,
) {
    val on = match.phase == Phase.RUNNING
    val goals = if (match.phase == Phase.UPCOMING || match.homeGoals == null) "–" else "${match.homeGoals}:${match.awayGoals ?: 0}"
    Text("${match.home} $goals ${match.away}", style = MaterialTheme.typography.titleSmall, maxLines = 1)
    Text(
        when (match.phase) {
            Phase.RUNNING -> match.minute?.let { "${it.trimEnd('\'')}'" } ?: "Now"
            Phase.FINISHED -> "Full time"
            Phase.POSTPONED -> "Postponed"
            Phase.UPCOMING -> match.kickoff?.atZone(ZoneId.systemDefault())?.format(KICKOFF).orEmpty()
        },
        style = MaterialTheme.typography.labelMedium, color = if (on) MaterialTheme.colorScheme.primary else quiet, maxLines = 1,
    )
}

/** Who can still score for him, and where he stands in the season. */
@Composable
private fun State(manager: LiveManager, seasonPlace: Int) = FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
    if (manager.blocked) Fact(R.drawable.i_block, "No points", "Gets no points this matchday", MaterialTheme.colorScheme.error)
    if (manager.playing > 0) Fact(R.drawable.i_sports_soccer, "${manager.playing}", "${manager.playing} playing now", MaterialTheme.colorScheme.primary)
    if (manager.toPlay > 0) Fact(R.drawable.i_schedule, "${manager.toPlay}", "${manager.toPlay} still to play")
    val total = String.format(Locale.US, "%,d", manager.seasonPoints)
    Fact(R.drawable.i_emoji_events, "#$seasonPlace", "Place $seasonPlace in the season with $total points")
}

@Composable
private fun Players(manager: LiveManager, last: Boolean, onPlayer: (String) -> Unit) = Column(
    Modifier.padding(horizontal = EDGE).fillMaxWidth().clip(if (last) RoundedCornerShape(bottomStart = 20.dp, bottomEnd = 20.dp) else RectangleShape)
        .background(MaterialTheme.colorScheme.surfaceContainer).padding(bottom = 8.dp),
) {
    if (manager.players.isEmpty()) Text("Line-up not visible", Modifier.padding(60.dp, 4.dp, 16.dp, 8.dp), color = quiet)
    manager.players.sortedWith(compareBy({ it.phase == Phase.UPCOMING }, { -it.points })).forEach { player ->
        Row(
            Modifier.fillMaxWidth().clickable { onPlayer(player.id) }.heightIn(min = 44.dp).padding(start = 22.dp, end = 50.dp), Arrangement.spacedBy(18.dp), Alignment.CenterVertically,
        ) {
            when (player.phase) {
                Phase.RUNNING -> Sym(R.drawable.i_sports_soccer, "Playing", 20.dp, MaterialTheme.colorScheme.primary)
                Phase.UPCOMING -> Sym(R.drawable.i_schedule, "Still to play", 20.dp, quiet)
                else -> Sym(R.drawable.i_check, "Finished", 20.dp, quiet)
            }
            Row(Modifier.weight(1f), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
                Text(player.name, Modifier.weight(1f, fill = false), style = MaterialTheme.typography.bodyLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (player.captain) Fact(R.drawable.i_star, "×2", "Captain, counts twice", MaterialTheme.colorScheme.primary)
            }
            Text(if (player.phase == Phase.UPCOMING) "–" else "${player.points}", style = MaterialTheme.typography.titleMedium, color = if (player.phase == Phase.UPCOMING) quiet else MaterialTheme.colorScheme.onSurface)
        }
    }
}

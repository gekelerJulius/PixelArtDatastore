package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.FavoriteBorder
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.PrimaryScrollableTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import app.kickscout.data.Candidate
import app.kickscout.data.PerformanceMatchDto
import app.kickscout.data.PlayerPage
import app.kickscout.data.gain
import app.kickscout.score.Forecast
import app.kickscout.score.ValueModel
import kotlin.math.roundToInt

private val PAGES = listOf("Score", "Matches", "Value", "Transfers")

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PlayerScreen(
    candidate: Candidate, state: UiState, selling: Boolean, snackbar: SnackbarHostState,
    onBack: () -> Unit, onWatch: (String, Boolean) -> Unit, onTrade: (Trade) -> Unit,
) {
    val snapshot = state.snapshot ?: return
    val player = candidate.player
    var section by rememberSaveable { mutableIntStateOf(0) }
    var trading by rememberSaveable { mutableStateOf(false) }
    val action = when {
        candidate.owned != null -> if (candidate.owned.offers.isEmpty()) "Sell" else "Sell · ${note(candidate, false)?.split(" · ")?.find { "offer" in it }}"
        candidate.listing?.myOffer != null -> "Change bid · ${money(candidate.listing.myOffer)}"
        candidate.listing != null && !candidate.listing.ended -> "Bid"
        else -> null
    }
    Scaffold(
        topBar = {
            Column(Modifier.background(MaterialTheme.colorScheme.surfaceContainer).statusBarsPadding()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    IconButton(onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") }
                    Text(player.name, Modifier.weight(1f), style = MaterialTheme.typography.titleLarge, maxLines = 1)
                    val watched = player.id in snapshot.watched
                    IconButton({ onWatch(player.id, !watched) }) {
                        Icon(
                            if (watched) Icons.Default.Favorite else Icons.Default.FavoriteBorder,
                            if (watched) "Remove from watchlist" else "Add to watchlist",
                            tint = if (watched) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                if (state.busy || state.page == null && state.error == null) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        bottomBar = {
            if (action != null) Column(Modifier.background(MaterialTheme.colorScheme.surfaceContainer).navigationBarsPadding()) {
                Button({ trading = true }, Modifier.fillMaxWidth().padding(16.dp, 10.dp), enabled = state.fresh && !state.trading) {
                    Text(if (state.trading) "Sending…" else if (!state.fresh) "Updating first…" else action)
                }
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { insets ->
        // Everything scrolls: a fixed header would leave small phones half a screen.
        Column(Modifier.fillMaxSize().padding(insets).verticalScroll(rememberScrollState())) {
            Hero(candidate, state.page, selling, state.history?.owners?.get(player.id)?.takeIf { !it.me }?.name)
            PrimaryScrollableTabRow(section, edgePadding = 0.dp, containerColor = Color.Transparent) {
                PAGES.forEachIndexed { i, title ->
                    Tab(
                        section == i, { section = i }, text = { Text(title, maxLines = 1) },
                        unselectedContentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            Column(Modifier.padding(20.dp), Arrangement.spacedBy(14.dp)) {
                state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                val page = state.page
                when {
                    section == 0 -> ScoreSection(candidate, selling, remember(snapshot, candidate) { if (candidate.owned == null) snapshot.gain(candidate) else null })
                    page == null -> Text("Loading…", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    section == 1 -> MatchesSection(page)
                    section == 2 -> ValueSection(page, state.forecasts[player.id])
                    else -> TransfersSection(page)
                }
            }
        }
    }
    if (trading) ModalBottomSheet({ trading = false }, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
        TradePanel(candidate, state) { trading = false; onTrade(it) }
    }
}

@Composable
private fun Hero(candidate: Candidate, page: PlayerPage?, selling: Boolean, owner: String?) {
    val player = candidate.player
    val profile = page?.profile
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Row(
        Modifier.fillMaxWidth().padding(16.dp, 4.dp), Arrangement.spacedBy(14.dp), Alignment.CenterVertically,
    ) {
        Photo(player, 84.dp, profile?.image ?: player.image, RoundedCornerShape(14.dp))
        Column(Modifier.weight(1f)) {
            Text(money(player.marketValue), style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            Text(
                listOfNotNull(
                    POSITIONS[player.position], profile?.teamName?.ifEmpty { null } ?: player.team, profile?.shirtNumber?.let { "#$it" },
                ).joinToString(" · "),
            )
            candidate.listing?.expiresAt?.let { TimeLeft(it) }
            note(candidate, selling, owner)?.let { Text(it, color = quiet, style = MaterialTheme.typography.bodySmall) }
            (profile?.statusText ?: player.statusText)?.ifBlank { null }?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
        }
        ScoreBadge(candidate, selling)
    }
    if (profile != null) FlowRow(
        Modifier.fillMaxWidth().padding(16.dp, 8.dp), Arrangement.spacedBy(14.dp), Arrangement.spacedBy(6.dp),
    ) {
        Stat("Points", "${profile.totalPoints}")
        Stat("Average", "${profile.averagePoints}")
        Stat("Started", "${profile.started}")
        if (player.position == 1) Stat("Clean sheets", "${profile.cleanSheets}") else {
            Stat("Goals", "${profile.goals}")
            Stat("Assists", "${profile.assists}")
        }
        Stat("Cards", "${profile.yellowCards + profile.yellowRedCards + profile.redCards}")
        Stat("Minutes", "${profile.secondsPlayed / 60}")
    }
}

@Composable
private fun Stat(label: String, value: String) = Column {
    Text(value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
    Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
private fun ScoreSection(candidate: Candidate, selling: Boolean, gain: Int?) {
    val card = candidate.card
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    if (card.estimated) Text("Estimate: his match history is not loaded yet.", color = quiet)
    card.fairPrice?.let { Text("Players with his points usually cost about ${money(it)}.") }
    if (gain != null) Text(
        if (gain > 0) "With him, your best eleven would score about $gain points more per match." else "He would not make your best eleven right now.",
        fontWeight = FontWeight.Medium,
    )
    card.factors.forEach { part ->
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row {
                Text(part.factor.label, Modifier.weight(1f), fontWeight = FontWeight.Medium)
                Text("${part.value}", fontWeight = FontWeight.Medium)
            }
            LinearProgressIndicator(
                { part.value / 100f }, Modifier.fillMaxWidth(), color = scale(part.value),
                trackColor = MaterialTheme.colorScheme.surfaceContainerHighest, drawStopIndicator = {},
            )
            Text(
                "${part.reason} · ${(part.weight * 100).roundToInt()}% of the score",
                style = MaterialTheme.typography.bodySmall, color = quiet,
            )
        }
    }
    if (card.availability < 0.995) {
        Text("Reduced to ${(card.availability * 100).roundToInt()}% because of: ${card.availabilityReason ?: "limited playing time"}")
    }
    if (selling) Text("The sell score is 100 minus his overall score.", style = MaterialTheme.typography.bodySmall, color = quiet)
    if (card.fixtures.isNotEmpty()) {
        Text("Next opponents (0 easy, 100 hard)", style = MaterialTheme.typography.titleSmall)
        card.fixtures.forEach {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Matchday ${it.fixture.day}", Modifier.widthIn(min = 110.dp), color = quiet)
                FixtureChip(it)
                Text(if (it.fixture.home) "  home" else "  away", Modifier.weight(1f), color = quiet)
                Text("${it.difficulty}")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun MatchesSection(page: PlayerPage) {
    if (page.seasons.isEmpty()) return Text("No matches on record.")
    val seasons = page.seasons.reversed()
    var season by rememberSaveable { mutableIntStateOf(0) }
    val played = seasons[season.coerceIn(seasons.indices)].matches.filter { it.matchStatus and 2 != 0 }.sortedBy { it.kickoff }
    var selected by remember(season) { mutableStateOf<Int?>(null) }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        seasons.take(4).forEachIndexed { i, it -> FilterChip(season == i, { season = i }, { Text(it.title) }) }
    }
    val minutes = played.filter { it.role == 5 || it.role == 3 }
    val average = if (minutes.isEmpty()) 0 else minutes.sumOf { it.points } / minutes.size
    Text("Line: $average points on average when he played", style = MaterialTheme.typography.bodySmall)
    PointsChart(
        played.map { it.day }, played.map { it.points },
        average, selected,
    ) { selected = if (selected == it) null else it }
    selected?.let(played::getOrNull)?.let { MatchRow(it, page) }
        ?: Text("Tap a bar for the match", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    Text("All matches", style = MaterialTheme.typography.titleSmall)
    played.reversed().forEach { MatchRow(it, page) }
}

@Composable
private fun MatchRow(match: PerformanceMatchDto, page: PlayerPage) {
    fun club(id: String) = page.clubs[id]?.ifEmpty { null } ?: "?"
    val part = when (match.role) {
        5 -> "started, ${match.minutes ?: ""}"
        3 -> "came on, ${match.minutes ?: ""}"
        4 -> "bench"
        else -> "not in the squad"
    }
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text("${match.day}", Modifier.widthIn(min = 32.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
        Column(Modifier.weight(1f)) {
            Text("${club(match.home)} ${match.homeGoals ?: "-"}:${match.awayGoals ?: "-"} ${club(match.away)}")
            Text(part, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Text("${match.points}", fontWeight = FontWeight.Medium)
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ValueSection(page: PlayerPage, forecast: Forecast?) {
    if (page.values.size < 2) return Text("No market value history yet.")
    var span by rememberSaveable { mutableIntStateOf(92) }
    val points = remember(page, span) { page.values.filter { it.day > page.values.last().day - span } }
    var selected by remember(span) { mutableStateOf<Int?>(null) }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        listOf(30 to "1 month", 92 to "3 months", 365 to "1 year").forEach { (days, label) ->
            FilterChip(span == days, { span = days }, { Text(label) })
        }
    }
    val at = points[selected?.coerceIn(points.indices) ?: points.lastIndex]
    Column {
        Text(exactMoney(at.value), style = MaterialTheme.typography.titleLarge)
        Text(dayLabel(at.day), color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    ValueChart(points, selected) { selected = it }
    if (forecast != null) Column {
        Text("In ${ValueModel.HORIZON} evenings: about ${change(forecast.change)} (${ahead(page.values.last().value, forecast)})", fontWeight = FontWeight.Medium)
        Text(
            "Four times out of five between ${change(forecast.low)} and ${change(forecast.high)}",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
    listOf(1 to "Last day", 7 to "7 days", 30 to "30 days", 90 to "90 days").forEach { (days, label) ->
        val now = page.values.last()
        page.values.lastOrNull { it.day <= now.day - days }?.let { then ->
            Row {
                Text(label, Modifier.weight(1f))
                Text("${signedMoney(now.value - then.value)} (${String.format(java.util.Locale.US, "%+.1f%%", (now.value - then.value) * 100.0 / then.value)})")
            }
        }
    }
    Row {
        Text("Lowest and highest in a year", Modifier.weight(1f))
        Text("${money(page.values.minOf { it.value })} / ${money(page.values.maxOf { it.value })}")
    }
}

@Composable
private fun TransfersSection(page: PlayerPage) {
    if (page.transfers.isEmpty()) return Text("No transfers in your league yet.")
    page.transfers.sortedByDescending { it.date }.forEach {
        val what = when {
            it.type == 0 -> "${it.buyer ?: "Someone"} got him in the draft"
            it.type == 4 -> "League reset"
            it.buyer != null -> "${it.buyer} bought him"
            else -> "Back to Kickbase"
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(what)
                Text(it.date.take(10), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (it.price > 0) Text(money(it.price), fontWeight = FontWeight.Medium)
        }
    }
}

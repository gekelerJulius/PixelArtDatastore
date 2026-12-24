package app.kickscout.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.height
import androidx.compose.material3.HorizontalDivider
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import app.kickscout.R
import app.kickscout.Reminders
import app.kickscout.score.FactorScore
import app.kickscout.score.RatedFixture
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

private val PAGES = listOf(
    R.drawable.i_star to "Score", R.drawable.i_sports_soccer to "Matches", R.drawable.i_trending_up to "Value", R.drawable.i_receipt_long to "Transfers",
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PlayerScreen(
    candidate: Candidate, state: UiState, selling: Boolean, snackbar: SnackbarHostState,
    onBack: () -> Unit, model: ScoutViewModel, onCompare: () -> Unit,
) {
    val snapshot = state.snapshot ?: return
    val player = candidate.player
    var section by rememberSaveable { mutableIntStateOf(0) }
    var trading by rememberSaveable { mutableStateOf(false) }
    val offers = candidate.owned?.offers?.size ?: 0
    val action = when {
        candidate.owned != null -> if (offers == 0) "Sell" else if (offers == 1) "Sell · 1 offer" else "Sell · $offers offers"
        candidate.listing?.myOffer != null -> "Change bid · ${money(candidate.listing.myOffer)}"
        candidate.listing != null && !candidate.listing.ended -> "Bid"
        else -> null
    }
    // Only for auctions that run long enough for a reminder to come before their end.
    val remindable = candidate.owned == null && candidate.listing?.expiresAt?.isAfter(clock.instant().plus(Reminders.LEAD)) == true
    val reminded = player.id in state.reminders
    val remind = askToNotify { model.remind(player.id, true) }
    Scaffold(
        topBar = {
            Column(Modifier.background(MaterialTheme.colorScheme.surface).statusBarsPadding()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    IconButton(onBack) { Sym(R.drawable.i_arrow_back, "Back", 26.dp) }
                    Text(player.name, Modifier.weight(1f), style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    val watched = player.id in snapshot.watched
                    IconButton({ model.watch(player.id, !watched) }) {
                        if (watched) Sym(R.drawable.i_favorite, "Remove from watchlist", 26.dp, MaterialTheme.colorScheme.primary)
                        else Sym(R.drawable.i_favorite_border, "Add to watchlist", 26.dp)
                    }
                }
                if (state.busy || state.page == null && state.error == null) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        bottomBar = {
            Row(
                Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer).navigationBarsPadding().padding(12.dp, 10.dp),
                Arrangement.spacedBy(8.dp),
            ) {
                if (action == null) BigButton("Compare", R.drawable.i_balance, Modifier.weight(1f), Look.SOFT, onClick = onCompare) else {
                    BigButton(
                        if (state.trading) "Sending…" else if (!state.fresh) "Updating…" else action,
                        if (candidate.owned != null) R.drawable.i_sell else R.drawable.i_gavel, Modifier.weight(1f), enabled = state.fresh && !state.trading,
                    ) { trading = true }
                    if (remindable) SideButton(
                        if (reminded) R.drawable.i_notifications_active else R.drawable.i_notifications_none, if (reminded) "Reminder is on" else "Remind me before the end", reminded,
                    ) { if (reminded) model.remind(player.id, false) else remind() }
                    SideButton(R.drawable.i_balance, "Compare", onClick = onCompare)
                }
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { insets ->
        // Everything scrolls: a fixed header would leave small phones half a screen.
        Column(Modifier.fillMaxSize().padding(insets).verticalScroll(rememberScrollState())) {
            Hero(candidate, state.page, selling, state.history?.owners?.get(player.id)?.takeIf { !it.me }?.name)
            Segments(PAGES, section, Modifier.padding(12.dp, 10.dp)) { section = it }
            Column(Modifier.padding(16.dp, 4.dp, 16.dp, 20.dp), Arrangement.spacedBy(14.dp)) {
                state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                val page = state.page
                when {
                    section == 0 -> ScoreSection(candidate, selling, remember(snapshot, candidate) { if (candidate.owned == null) snapshot.gain(candidate) else null })
                    page == null -> Notice("Loading…", R.drawable.i_sports_soccer)
                    section == 1 -> MatchesSection(page)
                    section == 2 -> ValueSection(page, state.forecasts[player.id])
                    else -> TransfersSection(page)
                }
            }
        }
    }
    if (trading) ModalBottomSheet({ trading = false }, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
        TradePanel(candidate, state) { trading = false; model.trade(it) }
    }
}

@Composable
private fun Hero(candidate: Candidate, page: PlayerPage?, selling: Boolean, owner: String?) {
    val player = candidate.player
    val profile = page?.profile
    val listing = candidate.listing
    Row(Modifier.fillMaxWidth().padding(16.dp, 4.dp), Arrangement.spacedBy(16.dp), Alignment.CenterVertically) {
        Face(candidate, 92.dp, profile?.image ?: player.image)
        Column(Modifier.weight(1f), Arrangement.spacedBy(5.dp)) {
            Text(money(player.marketValue), style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Fact(R.drawable.i_shield, player.team, "Plays for ${profile?.teamName?.ifEmpty { null } ?: player.team}")
                player.weekChange?.takeIf { it != 0L }?.let { Trend(it) }
                listing?.expiresAt?.let { TimeLeft(it) }
                (listing?.seller ?: owner)?.let { Fact(R.drawable.i_person, it, "Belongs to $it") }
                candidate.owned?.profit?.let { Fact(R.drawable.i_savings, signedMoney(it), "${signedMoney(it)} since you bought him") }
            }
            (profile?.statusText ?: player.statusText ?: candidate.card.availabilityReason)?.ifBlank { null }?.let {
                Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
            }
        }
        ScoreBadge(candidate, selling)
    }
    Tiles(
        Modifier.padding(12.dp, 8.dp, 12.dp, 0.dp),
        listOf(
            { Tile(R.drawable.i_bar_chart, "${profile?.averagePoints ?: player.averagePoints}", "Average", it) },
            { Tile(R.drawable.i_event_available, profile?.let { p -> "${p.started}" } ?: "–", "Started", it) },
            {
                if (player.position == 1) Tile(R.drawable.i_shield, profile?.let { p -> "${p.cleanSheets}" } ?: "–", "Clean", it)
                else Tile(R.drawable.i_sports_soccer, profile?.let { p -> "${p.goals}" } ?: "–", "Goals", it)
            },
            { Tile(R.drawable.i_auto_awesome, profile?.let { p -> "${p.assists}" } ?: "–", "Assists", it) },
        ),
    )
}

@Composable
private fun ScoreSection(candidate: Candidate, selling: Boolean, gain: Int?) {
    val card = candidate.card
    val price = candidate.price
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (gain != null) Tile(R.drawable.i_groups, if (gain > 0) "+$gain" else "0", "Your eleven", Modifier.weight(1f), if (gain > 0) MaterialTheme.colorScheme.primary else quiet)
        card.fairPrice?.let { Tile(R.drawable.i_savings, money(it), "Worth", Modifier.weight(1f), scale(if (it >= price) 100 else 0)) }
        card.fixtures.firstOrNull()?.let {
            Tile(R.drawable.i_stadium, it.fixture.opponent, if (it.fixture.home) "Next, home" else "Next, away", Modifier.weight(1f), scale(100 - it.difficulty))
        }
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(if (selling) "Why sell" else "Why this score", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        Info(
            "The score",
            "Tap a line for its reason.\n\n\"Your eleven\" is what he would add to your best eleven, in points per match. \"Worth\" is what players with his points usually cost." +
                (if (selling) "\n\nThe sell score is 100 minus his overall score." else "") + (if (card.estimated) "\n\nThis is an estimate, his match history is not loaded yet." else ""),
        )
    }
    if (card.availability < 0.995) Fact(
        R.drawable.i_warning, "Cut to ${(card.availability * 100).roundToInt()}%: ${card.availabilityReason ?: "plays little"}",
        "Score reduced to ${(card.availability * 100).roundToInt()}% because of: ${card.availabilityReason ?: "limited playing time"}", MaterialTheme.colorScheme.error,
    )
    card.factors.forEach { FactorLine(it) }
    if (card.fixtures.isNotEmpty()) {
        Text("Next opponents", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) { card.fixtures.forEach { Opponent(it, Modifier.weight(1f)) } }
    }
}

@Composable
private fun FactorLine(part: FactorScore) {
    var open by rememberSaveable(part.factor) { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).clickable { open = !open }.padding(vertical = 6.dp), Arrangement.spacedBy(6.dp)) {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Sym(part.factor.icon, null, 24.dp, scale(part.value))
            Column(Modifier.weight(1f), Arrangement.spacedBy(5.dp)) {
                Text(part.factor.short, style = MaterialTheme.typography.titleSmall)
                LinearProgressIndicator(
                    { part.value / 100f }, Modifier.fillMaxWidth().height(8.dp), color = scale(part.value),
                    trackColor = MaterialTheme.colorScheme.surfaceContainerHighest, drawStopIndicator = {},
                )
            }
            Text("${part.value}", Modifier.widthIn(min = 32.dp), style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, textAlign = TextAlign.End)
        }
        if (open) Text("${part.reason} · ${(part.weight * 100).roundToInt()}% of the score", Modifier.padding(start = 36.dp), style = MaterialTheme.typography.bodyMedium, color = quiet)
    }
}

/** Colour is the difficulty, the house a home match. */
@Composable
private fun Opponent(rated: RatedFixture, modifier: Modifier) = Column(
    modifier.clip(RoundedCornerShape(14.dp)).background(scale(100 - rated.difficulty).copy(alpha = 0.28f)).padding(2.dp, 10.dp).clearAndSetSemantics {
        contentDescription = "Matchday ${rated.fixture.day}: ${rated.fixture.opponent} ${if (rated.fixture.home) "home" else "away"}, difficulty ${rated.difficulty} of 100"
    },
    Arrangement.spacedBy(3.dp), Alignment.CenterHorizontally,
) {
    Text(rated.fixture.opponent, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold, maxLines = 1)
    Sym(if (rated.fixture.home) R.drawable.i_home else R.drawable.i_swap_horiz, null, 18.dp)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun MatchesSection(page: PlayerPage) {
    if (page.seasons.isEmpty()) return Notice("No matches yet", R.drawable.i_sports_soccer)
    val seasons = page.seasons.reversed()
    var season by rememberSaveable { mutableIntStateOf(0) }
    val played = seasons[season.coerceIn(seasons.indices)].matches.filter { it.matchStatus and 2 != 0 }.sortedBy { it.kickoff }
    var selected by remember(season) { mutableStateOf<Int?>(null) }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        seasons.take(4).forEachIndexed { i, it -> FilterChip(season == i, { season = i }, { Text(it.title) }) }
    }
    val minutes = played.filter { it.role == 5 || it.role == 3 }
    val average = if (minutes.isEmpty()) 0 else minutes.sumOf { it.points } / minutes.size
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Tile(R.drawable.i_bar_chart, "${played.sumOf { it.points }}", "Points", Modifier.weight(1f))
        Tile(R.drawable.i_star, "$average", "Per match", Modifier.weight(1f))
        Tile(R.drawable.i_event_available, "${played.count { it.role == 5 }}/${played.size}", "Started", Modifier.weight(1f))
    }
    PointsChart(
        played.map { it.day }, played.map { it.points },
        average, selected,
    ) { selected = if (selected == it) null else it }
    selected?.let(played::getOrNull)?.let { MatchRow(it, page) }
    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
    played.reversed().forEach { MatchRow(it, page) }
}

@Composable
private fun MatchRow(match: PerformanceMatchDto, page: PlayerPage) {
    fun club(id: String) = page.clubs[id]?.ifEmpty { null } ?: "?"
    val (icon, part) = when (match.role) {
        5 -> R.drawable.i_check to "Started"
        3 -> R.drawable.i_swap_horiz to "Came on"
        4 -> R.drawable.i_event_seat to "Stayed on the bench"
        else -> R.drawable.i_close to "Not in the squad"
    }
    Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
        Text("${match.day}", Modifier.widthIn(min = 26.dp), color = quiet)
        Sym(icon, part, 20.dp, if (match.role == 5) MaterialTheme.colorScheme.primary else quiet)
        Text("${club(match.home)} ${match.homeGoals ?: "-"}:${match.awayGoals ?: "-"} ${club(match.away)}", Modifier.weight(1f))
        if (match.role == 5 || match.role == 3) match.minutes?.let { Text(it, color = quiet) }
        Text("${match.points}", Modifier.widthIn(min = 38.dp), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, textAlign = TextAlign.End)
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ValueSection(page: PlayerPage, forecast: Forecast?) {
    if (page.values.size < 2) return Notice("No history yet", R.drawable.i_trending_up)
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
        Text(exactMoney(at.value), style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
        Text(dayLabel(at.day), color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    ValueChart(points, selected) { selected = it }
    if (forecast != null) Row(verticalAlignment = Alignment.CenterVertically) {
        Tile(R.drawable.i_insights, change(forecast.change), "In ${ValueModel.HORIZON} evenings", Modifier.weight(1f), scale(if (forecast.change > 0) 100 else 0))
        Info("Forecast", "About ${ahead(page.values.last().value, forecast)}. Four times out of five the change is between ${change(forecast.low)} and ${change(forecast.high)}.")
    }
    val now = page.values.last()
    Tiles(tiles = listOf(1 to "1 day", 7 to "7 days", 30 to "30 days", 90 to "90 days").mapNotNull { (days, label) ->
        page.values.lastOrNull { it.day <= now.day - days }?.let { then ->
            val moved = (now.value - then.value) * 100.0 / then.value
            { modifier: Modifier -> Tile(if (moved < 0) R.drawable.i_trending_down else R.drawable.i_trending_up, change(moved), label, modifier, scale(if (moved < 0) 0 else 100)) }
        }
    })
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Tile(R.drawable.i_trending_down, money(page.values.minOf { it.value }), "Year low", Modifier.weight(1f), quiet)
        Tile(R.drawable.i_trending_up, money(page.values.maxOf { it.value }), "Year high", Modifier.weight(1f), quiet)
    }
}

@Composable
private fun TransfersSection(page: PlayerPage) {
    if (page.transfers.isEmpty()) return Notice("No transfers yet", R.drawable.i_receipt_long)
    page.transfers.sortedByDescending { it.date }.forEach {
        val what = when {
            it.type == 0 -> "${it.buyer ?: "Someone"} (draft)"
            it.type == 4 -> "League reset"
            it.buyer != null -> it.buyer
            else -> "Kickbase"
        }
        Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
            Sym(if (it.buyer != null) R.drawable.i_person else R.drawable.i_storefront, null, 24.dp, quiet)
            Column(Modifier.weight(1f)) {
                Text(what, style = MaterialTheme.typography.titleSmall)
                Text(it.date.take(10), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (it.price > 0) Text(money(it.price), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        }
    }
}

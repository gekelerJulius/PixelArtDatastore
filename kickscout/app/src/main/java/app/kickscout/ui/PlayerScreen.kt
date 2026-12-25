package app.kickscout.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kickscout.R
import app.kickscout.Reminders
import app.kickscout.data.Candidate
import app.kickscout.data.PerformanceMatchDto
import app.kickscout.data.PlayerPage
import app.kickscout.data.ended
import app.kickscout.data.gain
import app.kickscout.score.FactorScore
import app.kickscout.score.Forecast
import app.kickscout.score.RatedFixture
import app.kickscout.score.ValueModel
import java.time.Duration
import java.util.Locale
import kotlin.math.min
import kotlin.math.roundToInt

private val PAGES = listOf(
    R.drawable.i_star to "Score", R.drawable.i_sports_soccer to "Matches", R.drawable.i_trending_up to "Value", R.drawable.i_receipt_long to "Transfers",
)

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
    val scroll = rememberScrollState()
    // Once his name has left the page it moves up into the bar.
    val away = with(LocalDensity.current) { 56.dp.toPx() }
    val named by remember { derivedStateOf { scroll.value > away } }
    Scaffold(
        topBar = {
            Row(Modifier.background(MaterialTheme.colorScheme.background).statusBarsPadding().fillMaxWidth().heightIn(min = 56.dp).padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onBack) { Sym(R.drawable.i_arrow_back, "Back", 24.dp) }
                AnimatedVisibility(named, Modifier.weight(1f), fadeIn(), fadeOut()) {
                    Text(player.name, Modifier.clearAndSetSemantics { }, style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                if (!named) Spacer(Modifier.weight(1f))
                IconButton(onCompare) { Sym(R.drawable.i_balance, "Compare", 24.dp) }
                // Only for auctions that run long enough for a reminder to come before their end.
                if (candidate.owned == null && candidate.listing?.expiresAt?.isAfter(clock.instant().plus(Reminders.LEAD)) == true) {
                    val remind = askToNotify { model.remind(player.id, true) }
                    if (player.id in state.reminders) IconButton({ model.remind(player.id, false) }) { Sym(R.drawable.i_notifications_active, "Reminder is on", 24.dp, MaterialTheme.colorScheme.primary) }
                    else IconButton(remind) { Sym(R.drawable.i_notifications_none, "Remind me before the end", 24.dp) }
                }
                if (player.id in snapshot.watched) IconButton({ model.watch(player.id, false) }) { Sym(R.drawable.i_favorite, "Remove from watchlist", 24.dp, MaterialTheme.colorScheme.primary) }
                else IconButton({ model.watch(player.id, true) }) { Sym(R.drawable.i_favorite_border, "Add to watchlist", 24.dp) }
            }
        },
        bottomBar = {
            if (action != null) Column(Modifier.background(MaterialTheme.colorScheme.background)) {
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                BigButton(
                    if (state.trading) "Sending…" else if (!state.fresh) "Updating…" else action, if (candidate.owned != null) R.drawable.i_sell else R.drawable.i_gavel,
                    Modifier.navigationBarsPadding().fillMaxWidth().padding(EDGE, 10.dp), enabled = state.fresh && !state.trading,
                ) { trading = true }
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { insets ->
        Box(Modifier.fillMaxSize().padding(insets).arriving()) {
            // Everything scrolls: a fixed header would leave small phones half a screen.
            Column(Modifier.fillMaxSize().verticalScroll(scroll).padding(bottom = 24.dp), Arrangement.spacedBy(16.dp)) {
                Hero(candidate, state.page, selling, state.history?.owners?.get(player.id)?.takeIf { !it.me }?.name)
                Segments(PAGES, section) { section = it }
                state.error?.let { Problem(it, Modifier.padding(horizontal = EDGE)) }
                Column(Modifier.arriving(section), Arrangement.spacedBy(16.dp)) {
                    val page = state.page
                    when {
                        section == 0 -> Column { ScoreSection(candidate, selling, remember(snapshot, candidate) { if (candidate.owned == null) snapshot.gain(candidate) else null }) }
                        page == null -> if (state.error == null) Skeleton() else Notice("Not loaded", R.drawable.i_warning)
                        section == 1 -> MatchesSection(page)
                        section == 2 -> ValueSection(page, state.forecasts[player.id])
                        else -> TransfersSection(page)
                    }
                }
            }
            if (state.busy || state.page == null && state.error == null) LinearProgressIndicator(Modifier.fillMaxWidth().height(2.dp), trackColor = Color.Transparent)
        }
    }
    if (trading) Sheet({ trading = false }) { TradePanel(candidate, state) { trading = false; model.trade(it) } }
}

@Composable
private fun Hero(candidate: Candidate, page: PlayerPage?, selling: Boolean, owner: String?) = Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
    val player = candidate.player
    val profile = page?.profile
    val listing = candidate.listing
    Row(Modifier.fillMaxWidth().padding(horizontal = EDGE + 4.dp), Arrangement.spacedBy(16.dp), Alignment.CenterVertically) {
        if (roomy()) Face(candidate, 76.dp, profile?.image ?: player.image)
        Column(Modifier.weight(1f), Arrangement.spacedBy(3.dp)) {
            Text(player.name, Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineSmall, maxLines = 2, overflow = TextOverflow.Ellipsis)
            Text(listOfNotNull(POSITIONS[player.position], profile?.teamName?.ifEmpty { null } ?: player.team).joinToString(" · "), color = quiet, maxLines = 1, overflow = TextOverflow.Ellipsis)
            (listing?.seller ?: owner)?.let { Fact(R.drawable.i_person, it, "Belongs to $it") }
            (profile?.statusText ?: player.statusText ?: candidate.card.availabilityReason)?.ifBlank { null }?.let {
                Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.labelLarge)
            }
        }
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)) {
            ScoreRing(candidate, selling, 72.dp)
            // The same ring means the opposite for his own players.
            Text(if (selling) "Sell score" else "Score", Modifier.clearAndSetSemantics { }, color = quiet, style = MaterialTheme.typography.labelMedium)
        }
    }
    Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth(), padding = 0.dp) {
        FlowRow(Modifier.fillMaxWidth().padding(20.dp, 16.dp), Arrangement.spacedBy(12.dp), itemVerticalAlignment = Alignment.CenterVertically) {
            Text(money(player.marketValue), style = MaterialTheme.typography.headlineLarge)
            player.weekChange?.takeIf { it != 0L }?.let { Trend(it) }
            Spacer(Modifier.weight(1f))
            val profit = candidate.owned?.profit
            if (profit != null) Aside(signedMoney(profit), "since you bought him", gain(profit >= 0))
            else listing?.expiresAt?.let { end -> if (!listing.ended) Aside(span(Duration.between(clock.instant(), end)), "left", MaterialTheme.colorScheme.onSurface) }
        }
        HorizontalDivider(Modifier.padding(horizontal = 16.dp), color = MaterialTheme.colorScheme.outlineVariant)
        Box(Modifier.padding(4.dp, 4.dp)) {
            Figures(
                listOf(
                    Stat("${profile?.averagePoints ?: player.averagePoints}", "Average", R.drawable.i_bar_chart),
                    Stat(profile?.let { "${it.started}" } ?: "–", "Started", R.drawable.i_event_available),
                    if (player.position == 1) Stat(profile?.let { "${it.cleanSheets}" } ?: "–", "Clean", R.drawable.i_shield)
                    else Stat(profile?.let { "${it.goals}" } ?: "–", "Goals", R.drawable.i_sports_soccer),
                    Stat(profile?.let { "${it.assists}" } ?: "–", "Assists", R.drawable.i_auto_awesome),
                ),
            )
        }
    }
}

@Composable
private fun Aside(value: String, label: String, colour: Color) = Column(horizontalAlignment = if (roomy()) Alignment.End else Alignment.Start) {
    Text(value, color = colour, style = MaterialTheme.typography.titleMedium)
    Text(label, color = quiet, style = MaterialTheme.typography.labelMedium)
}

@Composable
private fun ScoreSection(candidate: Candidate, selling: Boolean, gain: Int?) {
    val card = candidate.card
    val price = candidate.price
    if (card.availability < 0.995) Problem("Cut to ${(card.availability * 100).roundToInt()}%: ${card.availabilityReason ?: "plays little"}", Modifier.padding(EDGE, 0.dp, EDGE, 16.dp))
    Stats(
        listOfNotNull(
            gain?.let { Stat(if (it > 0) "+$it" else "0", "Your eleven", R.drawable.i_groups, if (it > 0) gain(true) else null) },
            card.fairPrice?.let { Stat(money(it), "Worth", R.drawable.i_savings, gain(it >= price)) },
            card.fixtures.firstOrNull()?.let { Stat(it.fixture.opponent, if (it.fixture.home) "Next, home" else "Next, away", R.drawable.i_stadium) },
        ),
    )
    Heading(
        if (selling) "Why sell" else "Why this score",
        "Tap a line for its reason.\n\n\"Your eleven\" is what he would add to your best eleven, in points per match. \"Worth\" is what players with his points usually cost." +
            (if (selling) "\n\nThe sell score is 100 minus his overall score." else "") + (if (card.estimated) "\n\nThis is an estimate, his match history is not loaded yet." else ""),
    )
    card.factors.forEachIndexed { i, it -> FactorLine(it, i, card.factors.size) }
    if (card.fixtures.isNotEmpty()) {
        Heading("Next opponents", "The bar is how hard the match is, from the opponent's place in the table, the value of the squad, and home or away.")
        Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth()) {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) { card.fixtures.forEach { Opponent(it, Modifier.weight(1f)) } }
        }
    }
}

@Composable
private fun FactorLine(part: FactorScore, i: Int, n: Int) {
    var open by rememberSaveable(part.factor) { mutableStateOf(false) }
    Slice(i, n, { open = !open }, 52.dp) {
        Sym(part.factor.icon, null, 24.dp, quiet)
        Column(Modifier.weight(1f).animateContentSize(), Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(part.factor.short, Modifier.weight(1f), style = MaterialTheme.typography.labelLarge)
                Text("${part.value}", style = MaterialTheme.typography.titleMedium)
            }
            Bar(part.value / 100f, scale(part.value))
            if (open) Text("${part.reason} · ${(part.weight * 100).roundToInt()}% of the score", color = quiet)
        }
    }
}

/** A share of a whole, drawn plainly. The number stands beside it. */
@Composable
private fun Bar(share: Float, colour: Color) {
    Box(Modifier.fillMaxWidth().height(6.dp).background(MaterialTheme.colorScheme.surfaceContainerHighest, CircleShape)) {
        Box(Modifier.fillMaxWidth(share.coerceIn(0.02f, 1f)).height(6.dp).background(colour, CircleShape))
    }
}

@Composable
private fun Opponent(rated: RatedFixture, modifier: Modifier) = Column(
    modifier.clearAndSetSemantics {
        contentDescription = "Matchday ${rated.fixture.day}: ${rated.fixture.opponent} ${if (rated.fixture.home) "home" else "away"}, difficulty ${rated.difficulty} of 100"
    },
    Arrangement.spacedBy(4.dp), Alignment.CenterHorizontally,
) {
    Text(rated.fixture.opponent, style = MaterialTheme.typography.titleSmall, maxLines = 1)
    Text(if (rated.fixture.home) "Home" else "Away", style = MaterialTheme.typography.labelSmall, color = quiet, maxLines = 1)
    Box(Modifier.padding(top = 4.dp)) { Bar(rated.difficulty / 100f, scale(100 - rated.difficulty)) }
}

/** Small round choices in a row: seasons, time spans. */
@Composable
private fun <T> Choices(options: List<Pair<T, String>>, chosen: T, onChoose: (T) -> Unit) = Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = EDGE), Arrangement.spacedBy(8.dp)) {
    options.forEach { (value, label) -> Chip(value == chosen, { onChoose(value) }, role = Role.RadioButton) { Text(label) } }
}

@Composable
private fun MatchesSection(page: PlayerPage) {
    if (page.seasons.isEmpty()) return Notice("No matches yet", R.drawable.i_sports_soccer)
    val seasons = page.seasons.reversed()
    var season by rememberSaveable { mutableIntStateOf(0) }
    val played = seasons[season.coerceIn(seasons.indices)].matches.filter { it.matchStatus and 2 != 0 }.sortedBy { it.kickoff }
    var selected by remember(season) { mutableStateOf<Int?>(null) }
    if (seasons.size > 1) Choices(seasons.take(4).mapIndexed { i, it -> i to it.title }, season) { season = it }
    if (played.isEmpty()) return Notice("No matches yet", R.drawable.i_sports_soccer)
    val minutes = played.filter { it.role == 5 || it.role == 3 }
    val average = if (minutes.isEmpty()) 0 else minutes.sumOf { it.points } / minutes.size
    Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth()) {
        Figures(
            listOf(
                Stat(String.format(Locale.US, "%,d", played.sumOf { it.points }), "Points"), Stat("$average", "Per match"),
                Stat("${played.count { it.role == 5 }}/${played.size}", "Started"),
            ),
        )
        Spacer(Modifier.height(16.dp))
        PointsChart(played.map { it.day }, played.map { it.points }, average, selected) { selected = if (selected == it) null else it }
        selected?.let(played::getOrNull)?.let { Row(Modifier.padding(top = 12.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) { MatchCells(it, page) } }
    }
    Column { played.reversed().forEachIndexed { i, it -> Slice(i, played.size) { MatchCells(it, page) } } }
}

@Composable
private fun RowScope.MatchCells(match: PerformanceMatchDto, page: PlayerPage) {
    fun club(id: String) = page.clubs[id]?.ifEmpty { null } ?: "?"
    val (icon, part) = when (match.role) {
        5 -> R.drawable.i_check to "Started"
        3 -> R.drawable.i_swap_horiz to "Came on"
        4 -> R.drawable.i_event_seat to "Stayed on the bench"
        else -> R.drawable.i_close to "Not in the squad"
    }
    Text("${match.day}", Modifier.widthIn(min = 24.dp), color = quiet, style = MaterialTheme.typography.labelLarge)
    BasicText(
        "${club(match.home)} ${match.homeGoals ?: "-"}:${match.awayGoals ?: "-"} ${club(match.away)}", Modifier.weight(1f),
        MaterialTheme.typography.bodyLarge.copy(MaterialTheme.colorScheme.onSurface), maxLines = 1,
        autoSize = TextAutoSize.StepBased(9.sp, MaterialTheme.typography.bodyLarge.fontSize, 0.5.sp),
    )
    if (roomy() && (match.role == 5 || match.role == 3)) match.minutes?.let { Text(it, color = quiet) }
    Sym(icon, part, 18.dp, if (match.role == 5) MaterialTheme.colorScheme.primary else quiet)
    Text("${match.points}", Modifier.widthIn(min = 36.dp), style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.End)
}

@Composable
private fun ValueSection(page: PlayerPage, forecast: Forecast?) {
    if (page.values.size < 2) return Notice("No history yet", R.drawable.i_trending_up)
    var span by rememberSaveable { mutableIntStateOf(92) }
    val points = remember(page, span) { page.values.filter { it.day > page.values.last().day - span } }
    var selected by remember(span) { mutableStateOf<Int?>(null) }
    Choices(listOf(30 to "1 month", 92 to "3 months", 365 to "1 year"), span) { span = it }
    val at = points[selected?.coerceIn(points.indices) ?: points.lastIndex]
    Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth()) {
        Text(exactMoney(at.value), style = MaterialTheme.typography.headlineMedium)
        Text(if (selected == null) "Today" else dayLabel(at.day), color = quiet)
        Spacer(Modifier.height(12.dp))
        ValueChart(points, selected) { selected = it }
    }
    val now = page.values.last()
    Stats(
        listOf(1 to "1 day", 7 to "7 days", 30 to "30 days", 90 to "90 days").mapNotNull { (days, label) ->
            page.values.lastOrNull { it.day <= now.day - days }?.let { then ->
                val moved = (now.value - then.value) * 100.0 / then.value
                Stat(change(moved), label, tint = gain(moved >= 0))
            }
        },
    )
    if (forecast != null) Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth(), padding = 8.dp) {
        Row(Modifier.padding(start = 8.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
            Badge(R.drawable.i_insights, MaterialTheme.colorScheme.primary)
            Column(Modifier.weight(1f)) {
                Text("Forecast", style = MaterialTheme.typography.titleMedium)
                Text("In ${ValueModel.HORIZON} evenings", color = quiet)
            }
            Text(change(forecast.change), color = gain(forecast.change > 0), style = MaterialTheme.typography.titleLarge)
            Info("Forecast", "About ${ahead(page.values.last().value, forecast)}. Four times out of five the change is between ${change(forecast.low)} and ${change(forecast.high)}.")
        }
    }
    Stats(listOf(Stat(money(page.values.minOf { it.value }), "Year low"), Stat(money(page.values.maxOf { it.value }), "Year high")))
}

@Composable
private fun TransfersSection(page: PlayerPage) {
    if (page.transfers.isEmpty()) return Notice("No transfers yet", R.drawable.i_receipt_long)
    Column {
        page.transfers.sortedByDescending { it.date }.forEachIndexed { i, it ->
            val what = when {
                it.type == 0 -> "${it.buyer ?: "Someone"} (draft)"
                it.type == 4 -> "League reset"
                it.buyer != null -> it.buyer
                else -> "Kickbase"
            }
            Slice(i, page.transfers.size, inset = 68.dp) {
                Badge(if (it.buyer != null) R.drawable.i_person else R.drawable.i_storefront, quiet)
                Column(Modifier.weight(1f)) {
                    Text(what, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text(dateLabel(it.date), color = quiet)
                }
                if (it.price > 0) Text(money(it.price), style = MaterialTheme.typography.titleMedium)
            }
        }
    }
}

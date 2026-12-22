package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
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
import androidx.compose.ui.autofill.ContentType
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.contentType
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.data.Candidate
import app.kickscout.data.LeagueDto
import app.kickscout.data.Snapshot
import app.kickscout.score.RatedFixture
import app.kickscout.score.Role
import java.time.Duration
import java.time.Instant
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

private enum class Page(val title: String) { BUY("Buy"), SELL("Sell"), ALL("All players") }

private val POSITIONS = mapOf(1 to "GK", 2 to "DEF", 3 to "MID", 4 to "FWD")

@Composable
fun LoginScreen(busy: Boolean, error: String?, onLogin: (String, String) -> Unit) {
    var email by rememberSaveable { mutableStateOf("") }
    // Not saveable: that would write the password into the activity's saved state on disk.
    var password by remember { mutableStateOf("") }
    val ready = !busy && email.isNotBlank() && password.isNotEmpty()
    Surface(Modifier.fillMaxSize()) {
        Column(
            Modifier.systemBarsPadding().imePadding().verticalScroll(rememberScrollState()).padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Text("KickScout", style = MaterialTheme.typography.headlineLarge, fontWeight = FontWeight.Bold)
            Text("Log in with your Kickbase account to rate your transfer market and your squad.")
            OutlinedTextField(
                email, { email = it }, Modifier.fillMaxWidth().semantics { contentType = ContentType.EmailAddress },
                label = { Text("Email") }, singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Email, imeAction = ImeAction.Next),
            )
            OutlinedTextField(
                password, { password = it }, Modifier.fillMaxWidth().semantics { contentType = ContentType.Password },
                label = { Text("Password") }, singleLine = true, visualTransformation = PasswordVisualTransformation(),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password, imeAction = ImeAction.Go),
                keyboardActions = KeyboardActions(onGo = { if (ready) onLogin(email, password) }),
            )
            if (error != null) Text(error, color = MaterialTheme.colorScheme.error)
            Button({ onLogin(email, password) }, Modifier.fillMaxWidth(), enabled = ready) {
                Text(if (busy) "Logging in…" else "Log in")
            }
            Text(
                "Your password goes to Kickbase only and is not stored. If you normally sign in with Google or " +
                    "Apple, set a password first with “Forgot password” in the Kickbase app.\n\n" +
                    "KickScout is unofficial and only reads. It never bids or sells for you.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ScoutScreen(
    state: UiState,
    onRefresh: () -> Unit,
    onLeague: (LeagueDto) -> Unit,
    onLogout: () -> Unit,
    onOpen: (Candidate) -> Unit,
    startPage: Int = 0,
) {
    var page by rememberSaveable { mutableIntStateOf(startPage) }
    var position by rememberSaveable { mutableStateOf<Int?>(null) }
    var affordable by rememberSaveable { mutableStateOf(false) }
    var open by rememberSaveable { mutableStateOf<String?>(null) }
    val snapshot = state.snapshot

    Scaffold(
        topBar = {
            Column(Modifier.background(MaterialTheme.colorScheme.surfaceContainer)) {
                Header(state, onRefresh, onLeague, onLogout)
                PrimaryTabRow(page, containerColor = Color.Transparent) {
                    Page.entries.forEach {
                        Tab(
                            page == it.ordinal, { page = it.ordinal }, text = { Text(it.title) },
                            unselectedContentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                if (state.busy) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
    ) { insets ->
        LazyColumn(Modifier.fillMaxSize().padding(insets), contentPadding = PaddingValues(bottom = 24.dp)) {
            state.error?.let { item { Notice(it, MaterialTheme.colorScheme.error) } }
            if (snapshot == null) {
                if (state.busy) item { Notice("Reading the market, every club and your squad. This takes a few seconds.") }
                return@LazyColumn
            }
            if (snapshot.gaps > 0) {
                item { Notice("${snapshot.gaps} requests to Kickbase failed, so some scores use less data.") }
            }
            item {
                Row(
                    Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    POSITIONS.forEach { (id, label) ->
                        FilterChip(position == id, { position = if (position == id) null else id }, { Text(label) })
                    }
                    if (page != Page.SELL.ordinal) {
                        FilterChip(affordable, { affordable = !affordable }, { Text("Within budget") })
                    }
                }
            }
            val source = when (Page.entries[page]) {
                Page.BUY -> snapshot.buy
                Page.SELL -> snapshot.sell
                Page.ALL -> snapshot.all
            }
            val shown = source.filter {
                (position == null || it.player.position == position) &&
                    (!affordable || page == Page.SELL.ordinal || it.price <= snapshot.budget.budget)
            }
            if (shown.isEmpty()) {
                item {
                    Notice(
                        when {
                            source.isNotEmpty() -> "Nobody matches these filters."
                            page == Page.BUY.ordinal -> "Nobody is on the transfer market right now."
                            else -> "No players yet."
                        },
                    )
                }
            }
            items(shown, key = { it.player.id }) { candidate ->
                PlayerRow(candidate, selling = page == Page.SELL.ordinal) {
                    open = candidate.player.id
                    onOpen(candidate)
                }
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            }
        }
    }

    snapshot?.candidates?.find { it.player.id == open }?.let { candidate ->
        ModalBottomSheet({ open = null }, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
            PlayerDetail(candidate, snapshot, selling = page == Page.SELL.ordinal)
        }
    }
}

@Composable
private fun Header(state: UiState, onRefresh: () -> Unit, onLeague: (LeagueDto) -> Unit, onLogout: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    Row(
        Modifier.statusBarsPadding().fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f).clip(RoundedCornerShape(8.dp)).clickable { menu = true }) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    state.league?.name ?: "KickScout", Modifier.weight(1f, fill = false),
                    style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
                Icon(Icons.Default.ArrowDropDown, "Choose league or log out")
            }
            state.snapshot?.budget?.let {
                val bids = it.afterBids?.takeIf { after -> after != it.budget }?.let { after -> " · ${money(after)} after bids" }
                Text("Budget ${money(it.budget)}${bids.orEmpty()}", style = MaterialTheme.typography.bodyMedium)
            }
            DropdownMenu(menu, { menu = false }) {
                state.leagues.forEach { DropdownMenuItem({ Text(it.name) }, { menu = false; onLeague(it) }) }
                HorizontalDivider()
                DropdownMenuItem({ Text("Log out") }, { menu = false; onLogout() })
            }
        }
        IconButton(onRefresh, enabled = !state.busy) { Icon(Icons.Default.Refresh, "Refresh") }
    }
}

@Composable
private fun Notice(text: String, color: Color = MaterialTheme.colorScheme.onSurfaceVariant) =
    Text(text, Modifier.padding(16.dp), color = color)

@Composable
private fun PlayerRow(candidate: Candidate, selling: Boolean, onClick: () -> Unit) {
    val player = candidate.player
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Row(
        Modifier.fillMaxWidth().clickable(onClick = onClick).padding(horizontal = 16.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically,
    ) {
        ScoreBadge(candidate, selling)
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    player.name, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium,
                    maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
                Text(money(candidate.price), style = MaterialTheme.typography.titleMedium)
            }
            // Flows onto a second line with large text instead of squeezing the first column.
            FlowRow(Modifier.fillMaxWidth(), Arrangement.SpaceBetween) {
                Text(
                    "${POSITIONS[player.position] ?: "?"} · ${player.team} · ${player.averagePoints} pts/match",
                    color = quiet, style = MaterialTheme.typography.bodyMedium,
                )
                player.weekChange?.takeIf { it != 0L }?.let { change ->
                    Text(
                        "${signedMoney(change)} / 7d", color = scale(if (change > 0) 100 else 0),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                candidate.card.fixtures.forEach { FixtureChip(it) }
            }
            note(candidate, selling)?.let {
                Text(it, color = quiet, style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

private fun note(candidate: Candidate, selling: Boolean): String? = listOfNotNull(
    candidate.card.availabilityReason,
    if (selling) candidate.owned?.profit?.let { "${signedMoney(it)} since you bought him" } else null,
    if (selling && candidate.owned?.listed == true) "On the market" else null,
    if (selling && candidate.owned?.needed == true) "Needed for a legal line-up" else null,
    if (!selling && candidate.owned != null) "In your squad" else null,
    candidate.listing?.let { listing ->
        listOfNotNull(
            listing.expiresAt?.let { remaining(it) },
            listing.seller?.let { "from $it" },
            listing.myOffer?.let { "you bid ${money(it)}" },
        ).joinToString(" · ").ifEmpty { null }
    },
).joinToString(" · ").ifEmpty { null }

@Composable
private fun ScoreBadge(candidate: Candidate, selling: Boolean) {
    val value = if (selling) candidate.card.sell else candidate.card.total
    // On the sell page a high number means "get rid of him", so the colour follows the player, not the number.
    // Totals bunch around 50, so the colour is spread wider than the number.
    val colour = scale((50 + (candidate.card.total - 50) * 1.7).roundToInt().coerceIn(0, 100))
    Box(
        Modifier.size(52.dp).background(colour.copy(alpha = 0.42f), RoundedCornerShape(14.dp)).semantics {
            contentDescription = if (selling) "Sell score $value" else "Buy score $value"
        },
        Alignment.Center,
    ) {
        Text(
            if (candidate.card.estimated) "~$value" else "$value",
            style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
private fun FixtureChip(rated: RatedFixture) {
    val fixture = rated.fixture
    // Upper case at home, lower case away: the convention of fantasy fixture tickers.
    val label = if (fixture.home) fixture.opponent.uppercase() else fixture.opponent.lowercase()
    Text(
        label, Modifier.background(scale(100 - rated.difficulty).copy(alpha = 0.28f), RoundedCornerShape(5.dp))
            .padding(horizontal = 6.dp, vertical = 2.dp)
            .semantics {
                contentDescription =
                    "${fixture.opponent} ${if (fixture.home) "home" else "away"}, difficulty ${rated.difficulty} of 100"
            },
        style = MaterialTheme.typography.labelMedium,
    )
}

@Composable
fun PlayerDetail(candidate: Candidate, snapshot: Snapshot, selling: Boolean) {
    val player = candidate.player
    val card = candidate.card
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Column(
        Modifier.verticalScroll(rememberScrollState()).padding(start = 20.dp, end = 20.dp, bottom = 32.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
            ScoreBadge(candidate, selling)
            Column {
                Text(player.name, style = MaterialTheme.typography.titleLarge)
                Text("${POSITIONS[player.position] ?: "?"} · ${player.team} · ${money(candidate.price)}", color = quiet)
            }
        }
        listOfNotNull(note(candidate, selling), player.statusText).forEach { Text(it) }
        val over = candidate.price - snapshot.budget.budget
        if (candidate.owned == null && over > 0) {
            Text("${money(over)} over your budget", color = MaterialTheme.colorScheme.error)
        }
        if (card.estimated) Text("Estimate: his match history is not loaded yet.", color = quiet)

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
                    "${part.reason} · ${(part.factor.weight * 100).roundToInt()}% of the score",
                    style = MaterialTheme.typography.bodySmall, color = quiet,
                )
            }
        }
        if (card.availability < 0.995) {
            Text("Reduced to ${(card.availability * 100).roundToInt()}% because of: ${card.availabilityReason ?: "limited playing time"}")
        }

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
        player.history?.takeLast(5)?.reversed()?.takeIf { it.isNotEmpty() }?.let { recent ->
            Text("Last matches", style = MaterialTheme.typography.titleSmall)
            recent.forEach {
                val part = when (it.role) {
                    Role.START -> "Started, ${it.minutes}'"
                    Role.SUB -> "Came on, ${it.minutes}'"
                    Role.BENCH -> "Bench"
                    Role.ABSENT -> "Not in the squad"
                }
                Row {
                    Text("Matchday ${it.day}", Modifier.widthIn(min = 110.dp), color = quiet)
                    Text(part, Modifier.weight(1f))
                    Text("${it.points} pts")
                }
            }
        }
        if (selling) {
            Text("The sell score is 100 minus his overall score.", style = MaterialTheme.typography.bodySmall, color = quiet)
        }
    }
}

internal fun money(value: Long): String = when {
    abs(value) >= 1_000_000 -> String.format(Locale.US, "€%.1fM", value / 1e6)
    abs(value) >= 1_000 -> String.format(Locale.US, "€%dk", value / 1000)
    else -> "€$value"
}.let { if (value < 0) "−" + it.replace("-", "") else it }

private fun signedMoney(value: Long) = if (value > 0) "+${money(value)}" else money(value)

private fun remaining(end: Instant): String {
    val left = Duration.between(Instant.now(), end)
    if (left.isNegative) return "ended, refresh to update"
    return "ends in " + if (left.toHours() > 0) "${left.toHours()}h ${left.toMinutes() % 60}m" else "${left.toMinutes() % 60}m"
}

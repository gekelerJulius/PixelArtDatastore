package app.kickscout.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.List
import androidx.compose.material.icons.filled.AccountCircle
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.ShoppingCart
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.data.Candidate
import app.kickscout.data.LeagueDto
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Snapshot
import app.kickscout.score.BidModel
import java.util.Locale

enum class Tab(val title: String, val icon: ImageVector) {
    MARKET("Buy", Icons.Default.ShoppingCart),
    SQUAD("Sell", Icons.Default.Person),
    PLAYERS("Find", Icons.Default.Search),
    LINEUP("Team", Icons.AutoMirrored.Filled.List),
    RIVALS("Rivals", Icons.Default.AccountCircle),
}

@Composable
fun App(model: ScoutViewModel) {
    val state = model.state
    if (!state.loggedIn) return LoginScreen(state.busy, state.error, model::login)
    val snackbar = remember { SnackbarHostState() }
    LaunchedEffect(state.message) {
        state.message?.let {
            snackbar.showSnackbar(it, withDismissAction = true)
            model.messageShown()
        }
    }
    var tab by rememberSaveable { mutableStateOf(Tab.MARKET) }
    val candidate = state.snapshot?.candidates?.find { it.player.id == state.open }
    // Keeps filters and scroll position while a player's page covers the list.
    val holder = rememberSaveableStateHolder()
    if (candidate != null) {
        BackHandler(onBack = model::close)
        PlayerScreen(candidate, state, selling = tab == Tab.SQUAD, snackbar, model::close, model::watch, model::trade)
    } else {
        holder.SaveableStateProvider("lists") {
            ScoutScreen(state, tab, { tab = it }, snackbar, model::refresh, model::choose, model::logout, model::open)
        }
    }
}

@Composable
private fun ScoutScreen(
    state: UiState,
    tab: Tab,
    onTab: (Tab) -> Unit,
    snackbar: SnackbarHostState,
    onRefresh: () -> Unit,
    onLeague: (LeagueDto) -> Unit,
    onLogout: () -> Unit,
    onOpen: (String) -> Unit,
) {
    val snapshot = state.snapshot
    Scaffold(
        topBar = {
            Column(Modifier.background(MaterialTheme.colorScheme.surfaceContainer)) {
                Header(state, onRefresh, onLeague, onLogout)
                if (state.busy) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        bottomBar = {
            NavigationBar {
                Tab.entries.forEach {
                    NavigationBarItem(tab == it, { onTab(it) }, { Icon(it.icon, null) }, label = { Text(it.title, maxLines = 1) })
                }
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { insets ->
        Column(Modifier.fillMaxSize().padding(insets)) {
            state.error?.let { Notice(it, MaterialTheme.colorScheme.error) }
            when {
                snapshot == null ->
                    if (state.busy) Notice("Reading the market, every club and your squad. This takes a few seconds.")
                tab == Tab.LINEUP -> Lineup(snapshot, onOpen)
                tab == Tab.RIVALS -> Rivals(state.history, state.historyNote, snapshot)
                else -> PlayerList(snapshot, tab, state.history?.model, onOpen)
            }
        }
    }
}

@Composable
private fun PlayerList(snapshot: Snapshot, tab: Tab, model: BidModel?, onOpen: (String) -> Unit) {
    var position by rememberSaveable { mutableStateOf<Int?>(null) }
    var affordable by rememberSaveable { mutableStateOf(false) }
    var bids by rememberSaveable { mutableStateOf(false) }
    var watched by rememberSaveable { mutableStateOf(false) }
    var query by rememberSaveable { mutableStateOf("") }
    val source = when (tab) { Tab.MARKET -> snapshot.buy; Tab.SQUAD -> snapshot.sell; else -> snapshot.all }
    val shown = source.filter {
        (position == null || it.player.position == position) && (tab == Tab.SQUAD || (
            (!affordable || it.price <= snapshot.budget.budget) &&
                (!watched || it.player.id in snapshot.watched) &&
                (!bids || tab != Tab.MARKET || it.listing?.myOffer != null) &&
                (tab != Tab.PLAYERS || it.player.name.contains(query.trim(), ignoreCase = true))
            ))
    }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        if (snapshot.gaps > 0) {
            item { Notice("${snapshot.gaps} requests to Kickbase failed, so some scores use less data.") }
        }
        if (tab == Tab.PLAYERS) item {
            OutlinedTextField(
                query, { query = it }, Modifier.fillMaxWidth().padding(16.dp, 8.dp), singleLine = true,
                label = { Text("Search by name") }, leadingIcon = { Icon(Icons.Default.Search, null) },
            )
        }
        item {
            Row(
                Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                POSITIONS.forEach { (id, label) ->
                    FilterChip(position == id, { position = if (position == id) null else id }, { Text(label) })
                }
                if (tab != Tab.SQUAD) {
                    if (tab == Tab.MARKET) FilterChip(bids, { bids = !bids }, { Text("My bids") })
                    FilterChip(watched, { watched = !watched }, { Text("Watchlist") })
                    FilterChip(affordable, { affordable = !affordable }, { Text("Within budget") })
                }
            }
        }
        if (shown.isEmpty()) item {
            Notice(
                when {
                    source.isNotEmpty() -> "Nobody matches these filters."
                    tab == Tab.MARKET -> "Nobody is on the transfer market right now."
                    else -> "No players yet."
                },
            )
        }
        items(shown, key = { it.player.id }) { candidate ->
            PlayerRow(candidate, tab == Tab.SQUAD, model) { onOpen(candidate.player.id) }
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        }
    }
}

@Composable
private fun Header(state: UiState, onRefresh: () -> Unit, onLeague: (LeagueDto) -> Unit, onLogout: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    Row(
        Modifier.statusBarsPadding().fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 8.dp, bottom = 8.dp),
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
private fun PlayerRow(candidate: Candidate, selling: Boolean, model: BidModel?, onClick: () -> Unit) {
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
            FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                candidate.card.fixtures.forEach { FixtureChip(it) }
            }
            note(candidate, selling)?.let { Text(it, color = quiet, style = MaterialTheme.typography.bodySmall) }
            if (!selling) remember(candidate, model) { model?.priceFor(candidate, 0.8) }?.let {
                Text("Bid about ${money(it)} for an 80% chance", style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun Lineup(snapshot: Snapshot, onOpen: (String) -> Unit) {
    val eleven = snapshot.eleven
    if (eleven == null) return Notice("Your squad cannot fill any of Kickbase's formations yet.")
    val cards = snapshot.sell.associateBy { it.player.id }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item {
            Column(Modifier.padding(16.dp)) {
                Text("Best line-up: ${eleven.formation}", style = MaterialTheme.typography.titleLarge)
                Text(
                    "About ${eleven.expected} points expected in the next match, from average points, the chance to start " +
                        "and the opponent. Set it in the Kickbase app.",
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        fun LazyListScope.rows(picks: List<app.kickscout.score.Pick>) = items(picks, key = { it.player.id }) { pick ->
            Row(
                Modifier.fillMaxWidth().clickable { onOpen(pick.player.id) }.padding(16.dp, 10.dp),
                Arrangement.spacedBy(10.dp), Alignment.CenterVertically,
            ) {
                Text(POSITIONS[pick.player.position] ?: "?", color = MaterialTheme.colorScheme.onSurfaceVariant)
                Text(pick.player.name, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                cards[pick.player.id]?.card?.fixtures?.firstOrNull()?.let { FixtureChip(it) }
                Text("${pick.expected} pts", fontWeight = FontWeight.Medium)
            }
        }
        rows(eleven.picks)
        if (eleven.bench.isNotEmpty()) {
            item { Text("Bench", Modifier.padding(16.dp, 12.dp, 16.dp, 4.dp), style = MaterialTheme.typography.titleSmall) }
            rows(eleven.bench)
        }
    }
}

@Composable
private fun Rivals(history: LeagueHistory?, note: String?, snapshot: Snapshot) {
    if (history == null) return Notice(note ?: "No transfer history yet.")
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
        item {
            val real = snapshot.budget.budget
            val gap = history.rivals.find { it.me }?.let { real - it.money }
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Who can outbid you", style = MaterialTheme.typography.titleLarge)
                Text(
                    "Money is estimated from every purchase and sale this season. Bonuses are not visible." +
                        gap?.let { " For you the estimate is ${money(kotlin.math.abs(it))} too ${if (it >= 0) "low" else "high"}, so expect something similar for the others." }.orEmpty(),
                    color = quiet,
                )
            }
        }
        items(history.rivals) { rival ->
            Column(Modifier.fillMaxWidth().padding(16.dp, 10.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Row {
                    Text(
                        if (rival.me) "${rival.name} (you)" else rival.name, Modifier.weight(1f),
                        style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                    Text(money(rival.money), style = MaterialTheme.typography.titleMedium)
                }
                Text("${rival.points} points · team worth ${money(rival.teamValue)}", color = quiet, style = MaterialTheme.typography.bodyMedium)
                rival.medianPremium?.let {
                    Text(
                        "Won ${rival.auctionsWon} auctions, typically at ${String.format(Locale.US, "%+.0f%%", it)} on market value",
                        color = quiet, style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        }
    }
}

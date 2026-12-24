package app.kickscout.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.List
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.ShoppingCart
import androidx.compose.material3.AssistChip
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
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
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.data.Candidate
import app.kickscout.data.LeagueDto
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Snapshot
import app.kickscout.score.Forecast
import app.kickscout.score.growth
import java.time.Duration

enum class Tab(val title: String, val icon: ImageVector) {
    TODAY("Today", Icons.Default.Home),
    MARKET("Buy", Icons.Default.ShoppingCart),
    TEAM("Team", Icons.Default.Person),
    PLAYERS("Find", Icons.Default.Search),
    LEAGUE("Rivals", Icons.AutoMirrored.Filled.List),
}

private enum class Sort(val label: String, val order: Comparator<Candidate>) {
    SCORE("Best score", compareByDescending { it.card.total }),
    ENDING("Ending first", compareBy(nullsLast()) { it.listing?.expiresAt }),
    POINTS("Most points", compareByDescending { it.player.averagePoints }),
    RISING("Rising fastest", compareByDescending { growth(it.player.weekChange, it.player.marketValue) }),
    CHEAP("Cheapest", compareBy { it.price }),
    /** Ordered in the list itself: the forecasts are not part of a candidate. */
    FORECAST("Value forecast", compareBy { 0 }),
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
    var tab by rememberSaveable { mutableStateOf(Tab.TODAY) }
    val candidate = state.snapshot?.candidates?.find { it.player.id == state.open }
    // Keeps filters and scroll position while a player's page covers the list.
    val holder = rememberSaveableStateHolder()
    if (candidate != null) {
        BackHandler(onBack = model::close)
        PlayerScreen(candidate, state, selling = candidate.owned != null, snackbar, model::close, model::watch, model::trade)
    } else {
        holder.SaveableStateProvider("lists") {
            // Behind the other handlers: a rival's squad closes first.
            BackHandler(tab != Tab.TODAY) { tab = Tab.TODAY }
            ScoutScreen(state, tab, { tab = it }, snackbar, model)
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ScoutScreen(
    state: UiState,
    tab: Tab,
    onTab: (Tab) -> Unit,
    snackbar: SnackbarHostState,
    model: ScoutViewModel,
) {
    val tabs = rememberSaveableStateHolder()
    var matchday by rememberSaveable { mutableStateOf(false) }
    var pulled by remember { mutableStateOf(false) }
    if (!state.busy) pulled = false
    val snapshot = state.snapshot
    Scaffold(
        topBar = {
            Column(Modifier.background(MaterialTheme.colorScheme.surfaceContainer)) {
                Header(state, model::refresh, model::choose, model::logout)
                if (state.busy && !pulled) LinearProgressIndicator(Modifier.fillMaxWidth())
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
        PullToRefreshBox(pulled, { pulled = true; model.refresh() }, Modifier.fillMaxSize().padding(insets)) {
            Column(Modifier.fillMaxSize()) {
                state.error?.let { Notice(it, MaterialTheme.colorScheme.error) }
                if (snapshot == null) {
                    if (state.busy) Notice("Reading the market, every club and your squad. This takes a few seconds, but only the first time.")
                } else tabs.SaveableStateProvider(tab) {
                    when (tab) {
                        Tab.TODAY -> Today(state, snapshot, model::open, onTab, { matchday = true; onTab(Tab.LEAGUE) }, model::checkAgainstPast, model::setAlerts)
                        Tab.TEAM -> Team(state, snapshot, model::open, model::trade)
                        Tab.LEAGUE -> League(model, snapshot, matchday) { matchday = it }
                        else -> PlayerList(snapshot, tab, state.history, state.forecasts, model::open)
                    }
                }
            }
        }
    }
}

@Composable
private fun PlayerList(snapshot: Snapshot, tab: Tab, history: LeagueHistory?, forecasts: Map<String, Forecast>, onOpen: (String) -> Unit) {
    var position by rememberSaveable { mutableStateOf<Int?>(null) }
    var affordable by rememberSaveable { mutableStateOf(false) }
    var bids by rememberSaveable { mutableStateOf(false) }
    var watched by rememberSaveable { mutableStateOf(false) }
    var query by rememberSaveable { mutableStateOf("") }
    var sort by rememberSaveable { mutableStateOf(Sort.SCORE) }
    val source = if (tab == Tab.MARKET) snapshot.buy else snapshot.all
    val shown = source.filter {
        (position == null || it.player.position == position) && (!affordable || it.price <= snapshot.budget.budget) &&
            (!watched || it.player.id in snapshot.watched) && (!bids || it.listing?.myOffer != null) &&
            it.player.name.contains(query.trim(), ignoreCase = true)
    }.sortedWith(if (sort == Sort.FORECAST) compareByDescending { forecasts[it.player.id]?.change ?: -100.0 } else sort.order)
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
                SortChip(sort, tab, forecasts.isNotEmpty()) { sort = it }
                POSITIONS.forEach { (id, label) ->
                    FilterChip(position == id, { position = if (position == id) null else id }, { Text(label) })
                }
                if (tab == Tab.MARKET) FilterChip(bids, { bids = !bids }, { Text("My bids") })
                FilterChip(watched, { watched = !watched }, { Text("Watchlist") })
                FilterChip(affordable, { affordable = !affordable }, { Text("Within budget") })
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
            PlayerRow(
                candidate, model = history?.model, forecast = forecasts[candidate.player.id].takeIf { sort == Sort.FORECAST }, owner = history?.owners?.get(candidate.player.id)?.takeIf { !it.me }?.name,
            ) { onOpen(candidate.player.id) }
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        }
    }
}

@Composable
private fun SortChip(sort: Sort, tab: Tab, forecasts: Boolean, onSort: (Sort) -> Unit) {
    var open by remember { mutableStateOf(false) }
    Box {
        AssistChip({ open = true }, { Text(sort.label) }, trailingIcon = { Icon(Icons.Default.ArrowDropDown, "Change order") })
        DropdownMenu(open, { open = false }) {
            Sort.entries.filter { (it != Sort.ENDING && (it != Sort.FORECAST || forecasts)) || (tab == Tab.MARKET && it == Sort.ENDING) }.forEach {
                DropdownMenuItem({ Text(it.label) }, { open = false; onSort(it) })
            }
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
            if (state.snapshot != null && !state.fresh) Text(
                "Saved ${span(Duration.between(state.snapshot.loadedAt, clock.instant()))} ago" + if (state.busy) ", updating…" else "",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            DropdownMenu(menu, { menu = false }) {
                state.leagues.forEach { DropdownMenuItem({ Text(it.name) }, { menu = false; onLeague(it) }) }
                HorizontalDivider()
                DropdownMenuItem({ Text("Log out") }, { menu = false; onLogout() })
            }
        }
        IconButton(onRefresh, enabled = !state.busy) { Icon(Icons.Default.Refresh, "Refresh") }
    }
}

package app.kickscout.ui

import android.Manifest
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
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
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.LeagueDto
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Snapshot
import app.kickscout.score.Forecast
import app.kickscout.score.growth
import java.time.Duration

enum class Tab(val title: String, val icon: Int) {
    TODAY("Today", R.drawable.i_home),
    MARKET("Buy", R.drawable.i_shopping_cart),
    TEAM("Team", R.drawable.i_groups),
    PLAYERS("Find", R.drawable.i_search),
    LEAGUE("Rivals", R.drawable.i_emoji_events),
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
    var page by rememberSaveable { mutableStateOf<Page?>(null) }
    var pair by rememberSaveable { mutableStateOf(listOf("", "")) }
    val snapshot = state.snapshot
    if (candidate != null) {
        BackHandler(onBack = model::close)
        PlayerScreen(candidate, state, selling = candidate.owned != null, snackbar, model::close, model) {
            pair = listOf(candidate.player.id, "")
            page = Page.COMPARE
            model.close()
        }
    } else if (page != null && snapshot != null) holder.SaveableStateProvider("page") {
        BackHandler { page = null }
        when (page!!) {
            Page.COMPARE -> SubPage("Compare", { page = null }) {
                Compare(snapshot, pair, { slot, player -> pair = pair.mapIndexed { i, old -> if (i == slot) player else old } }, model::complete, model::open)
            }
            Page.DEALS -> SubPage("Profit", { page = null }) { Deals(state.history, state.historyNote, snapshot, model::open) }
            Page.CHECK -> SubPage("Score check", { page = null }) { TrackRecord(state, model::checkAgainstPast) }
        }
    } else {
        holder.SaveableStateProvider("lists") {
            // Behind the other handlers: a rival's squad closes first.
            BackHandler(tab != Tab.TODAY) { tab = Tab.TODAY }
            ScoutScreen(state, tab, { tab = it }, { page = it }, snackbar, model)
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ScoutScreen(
    state: UiState,
    tab: Tab,
    onTab: (Tab) -> Unit,
    onPage: (Page) -> Unit,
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
            Column(Modifier.background(MaterialTheme.colorScheme.surface)) {
                Header(state, model::refresh, model::choose, model::logout, model::setAlerts)
                if (state.busy && !pulled) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        bottomBar = {
            NavigationBar {
                Tab.entries.forEach {
                    NavigationBarItem(tab == it, { onTab(it) }, { Sym(it.icon, null, 26.dp) }, label = { Text(it.title, maxLines = 1) })
                }
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { insets ->
        PullToRefreshBox(pulled, { pulled = true; model.refresh() }, Modifier.fillMaxSize().padding(insets)) {
            Column(Modifier.fillMaxSize()) {
                state.error?.let { Notice(it, R.drawable.i_warning, MaterialTheme.colorScheme.error) }
                if (snapshot == null) {
                    if (state.busy) Notice("Loading your league…", R.drawable.i_sports_soccer)
                } else tabs.SaveableStateProvider(tab) {
                    when (tab) {
                        Tab.TODAY -> Today(state, snapshot, model::open, onTab, onPage) { matchday = true; onTab(Tab.LEAGUE) }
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
            item { Notice("${snapshot.gaps} requests failed, some scores are rough", R.drawable.i_warning) }
        }
        if (tab == Tab.PLAYERS) item {
            OutlinedTextField(
                query, { query = it }, Modifier.fillMaxWidth().padding(16.dp, 8.dp), singleLine = true,
                shape = RoundedCornerShape(18.dp), label = { Text("Name") }, leadingIcon = { Sym(R.drawable.i_search) },
            )
        }
        item {
            Row(
                Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                SortChip(sort, tab, forecasts.isNotEmpty()) { sort = it }
                FilterIcon(R.drawable.i_favorite, "Watchlist", watched) { watched = !watched }
                FilterIcon(R.drawable.i_account_balance_wallet, "Within budget", affordable) { affordable = !affordable }
                if (tab == Tab.MARKET) FilterIcon(R.drawable.i_gavel, "My bids", bids) { bids = !bids }
                POSITIONS.forEach { (id, label) -> Filter(position == id, { position = if (position == id) null else id }) { Text(label, style = MaterialTheme.typography.titleSmall) } }
            }
        }
        if (shown.isEmpty()) item {
            Notice(
                when {
                    source.isNotEmpty() -> "Nobody matches"
                    tab == Tab.MARKET -> "The market is empty"
                    else -> "No players yet."
                },
                R.drawable.i_search,
            )
        }
        items(shown, key = { it.player.id }) { candidate ->
            PlayerRow(
                candidate, model = history?.model, forecast = forecasts[candidate.player.id].takeIf { sort == Sort.FORECAST }, owner = history?.owners?.get(candidate.player.id)?.takeIf { !it.me }?.name,
            ) { onOpen(candidate.player.id) }
        }
    }
}

@Composable
private fun SortChip(sort: Sort, tab: Tab, forecasts: Boolean, onSort: (Sort) -> Unit) {
    var open by remember { mutableStateOf(false) }
    Box {
        Filter(false, { open = true }) {
            Sym(R.drawable.i_swap_vert, "Order", 22.dp)
            Text(sort.label, style = MaterialTheme.typography.titleSmall)
        }
        DropdownMenu(open, { open = false }) {
            Sort.entries.filter { (it != Sort.ENDING && (it != Sort.FORECAST || forecasts)) || (tab == Tab.MARKET && it == Sort.ENDING) }.forEach {
                DropdownMenuItem({ Text(it.label) }, { open = false; onSort(it) })
            }
        }
    }
}

/** A big chip: filled when it is on. */
@Composable
private fun Filter(on: Boolean, onClick: () -> Unit, content: @Composable () -> Unit) = Row(
    Modifier.heightIn(min = 46.dp).clip(RoundedCornerShape(15.dp))
        .background(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceContainer)
        .clickable(role = Role.Checkbox, onClick = onClick).semantics { selected = on }.padding(horizontal = 14.dp),
    Arrangement.spacedBy(6.dp), Alignment.CenterVertically,
) {
    CompositionLocalProvider(LocalContentColor provides if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface) { content() }
}

@Composable
private fun FilterIcon(icon: Int, label: String, on: Boolean, onClick: () -> Unit) = Filter(on, onClick) { Sym(icon, label, 22.dp) }

@Composable
private fun Header(state: UiState, onRefresh: () -> Unit, onLeague: (LeagueDto) -> Unit, onLogout: () -> Unit, onAlerts: (Boolean) -> Unit) {
    var menu by remember { mutableStateOf(false) }
    var alerts by remember { mutableStateOf(false) }
    Row(
        Modifier.statusBarsPadding().fillMaxWidth().padding(start = 18.dp, end = 4.dp, top = 8.dp, bottom = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f).clip(RoundedCornerShape(8.dp)).clickable { menu = true }) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    state.league?.name ?: "KickScout", Modifier.weight(1f, fill = false),
                    style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
                Sym(R.drawable.i_arrow_drop_down, "Choose league or log out", 26.dp)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                state.snapshot?.budget?.let {
                    val colour = if (it.budget < 0) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary
                    Fact(R.drawable.i_account_balance_wallet, money(it.budget), "Budget ${money(it.budget)}", colour, MaterialTheme.typography.titleSmall)
                    it.afterBids?.takeIf { after -> after != it.budget }?.let { after ->
                        Fact(R.drawable.i_gavel, money(after), "${money(after)} left if all your bids win", if (after < 0) MaterialTheme.colorScheme.error else quiet, MaterialTheme.typography.titleSmall)
                    }
                }
                if (state.snapshot != null && !state.fresh) {
                    val age = span(Duration.between(state.snapshot.loadedAt, clock.instant()))
                    Fact(R.drawable.i_history, age, "Saved $age ago")
                }
            }
            DropdownMenu(menu, { menu = false }) {
                state.leagues.forEach { DropdownMenuItem({ Text(it.name) }, { menu = false; onLeague(it) }, leadingIcon = { Sym(R.drawable.i_emoji_events) }) }
                HorizontalDivider()
                DropdownMenuItem({ Text("Log out") }, { menu = false; onLogout() }, leadingIcon = { Sym(R.drawable.i_logout) })
            }
        }
        IconButton({ alerts = true }) {
            if (state.alerts) Sym(R.drawable.i_notifications_active, "Alerts are on", 26.dp, MaterialTheme.colorScheme.primary)
            else Sym(R.drawable.i_notifications_none, "Alerts are off", 26.dp)
        }
        IconButton(onRefresh, enabled = !state.busy) { Sym(R.drawable.i_refresh, "Refresh", 26.dp) }
    }
    if (alerts) Alerts(state.alerts, onAlerts) { alerts = false }
}

@Composable
private fun Alerts(on: Boolean, onChange: (Boolean) -> Unit, onClose: () -> Unit) {
    val permission = askToNotify { onChange(true) }
    AlertDialog(
        onClose, { TextButton(onClose) { Text("Done") } }, icon = { Sym(R.drawable.i_notifications_active, null, 30.dp) },
        title = {
            Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) {
                Text("Alerts")
                Switch(on, { if (it) permission() else onChange(false) })
            }
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Fact(R.drawable.i_mail, "New offers", "New offers")
                Fact(R.drawable.i_whatshot, "Top and watchlist players", "Top and watchlist players on the market")
                Fact(R.drawable.i_groups, "Line-up, day before kick-off", "Line-up and budget problems the day before kick-off")
                Fact(R.drawable.i_schedule, "Checks about every 2 hours", "Checks about every 2 hours")
            }
        },
    )
}

/** Android 13 asks the user first; without a yes [then] would be promised and never heard. */
@Composable
internal fun askToNotify(then: () -> Unit): () -> Unit {
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted -> if (granted) then() }
    return { if (Build.VERSION.SDK_INT >= 33) launcher.launch(Manifest.permission.POST_NOTIFICATIONS) else then() }
}

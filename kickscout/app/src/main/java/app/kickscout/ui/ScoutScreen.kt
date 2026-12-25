package app.kickscout.ui

import android.Manifest
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Snapshot
import app.kickscout.data.gain
import app.kickscout.score.Forecast
import app.kickscout.score.ValueModel
import app.kickscout.score.growth
import java.time.Duration
import kotlin.math.max
import kotlin.math.min
import kotlinx.coroutines.launch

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

/** Wide screens keep a phone's line length. */
@Composable
fun App(model: ScoutViewModel) = Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
    Box(contentAlignment = Alignment.TopCenter) { Box(Modifier.widthIn(max = 640.dp)) { Pages(model) } }
}

@Composable
private fun Pages(model: ScoutViewModel) {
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
    var rival by rememberSaveable { mutableStateOf("") }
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
            Page.RIVAL -> {
                val manager = state.history?.rivals?.find { it.id == rival }
                SubPage(manager?.name ?: "Rival", { page = null }) { Squad(manager, state.history, snapshot, model::open) }
            }
        }
    } else {
        holder.SaveableStateProvider("lists") {
            BackHandler(tab != Tab.TODAY) { tab = Tab.TODAY }
            ScoutScreen(state, tab, { tab = it }, { page = it }, { rival = it; page = Page.RIVAL }, snackbar, model)
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ScoutScreen(
    state: UiState, tab: Tab, onTab: (Tab) -> Unit, onPage: (Page) -> Unit, onRival: (String) -> Unit, snackbar: SnackbarHostState, model: ScoutViewModel,
) {
    val tabs = rememberSaveableStateHolder()
    var matchday by rememberSaveable { mutableStateOf(false) }
    var pulled by remember { mutableStateOf(false) }
    if (!state.busy) pulled = false
    val snapshot = state.snapshot
    Scaffold(
        topBar = { Header(state, model, onPage) },
        bottomBar = {
            Column {
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                NavigationBar(containerColor = MaterialTheme.colorScheme.background) {
                    Tab.entries.forEach {
                        NavigationBarItem(
                            tab == it, { onTab(it) }, { Sym(it.icon, null, 24.dp) }, label = { Text(it.title, maxLines = 1) },
                            colors = NavigationBarItemDefaults.colors(selectedTextColor = MaterialTheme.colorScheme.onSurface, unselectedIconColor = quiet, unselectedTextColor = quiet),
                        )
                    }
                }
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { insets ->
        PullToRefreshBox(pulled, { pulled = true; model.refresh() }, Modifier.fillMaxSize().padding(insets)) {
            Column(Modifier.fillMaxSize()) {
                if (snapshot != null) state.error?.let { Problem(it, Modifier.padding(EDGE, 4.dp)) }
                if (snapshot == null) {
                    if (state.error != null) Notice(state.error, R.drawable.i_warning, "Try again", model::refresh) else Skeleton()
                } else tabs.SaveableStateProvider(tab) {
                    Box(Modifier.fillMaxSize().arriving()) {
                        when (tab) {
                            Tab.TODAY -> Today(state, snapshot, model::open, onTab, onPage) { matchday = true; onTab(Tab.LEAGUE) }
                            Tab.TEAM -> Team(state, snapshot, model::open, model::trade)
                            Tab.LEAGUE -> League(model, matchday, { matchday = it }, onRival)
                            else -> PlayerList(snapshot, tab, state.history, state.forecasts, model::open)
                        }
                    }
                }
            }
            // Over the page, so that nothing moves when it comes and goes.
            if (state.busy && !pulled) LinearProgressIndicator(Modifier.fillMaxWidth().height(2.dp), trackColor = Color.Transparent)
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
    Column(Modifier.fillMaxSize()) {
        // Stays in place while the list scrolls: whoever is far down still sees what is filtered.
        if (tab == Tab.PLAYERS) SearchField(query, Modifier.padding(EDGE, 4.dp)) { query = it }
        Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = EDGE), Arrangement.spacedBy(8.dp)) {
            SortChip(sort, tab, forecasts.isNotEmpty()) { sort = it }
            POSITIONS.forEach { (id, label) -> Chip(position == id, { position = if (position == id) null else id }) { Text(label) } }
            Chip(watched, { watched = !watched }) { Sym(R.drawable.i_favorite, "Watchlist", 18.dp) }
            Chip(affordable, { affordable = !affordable }) { Sym(R.drawable.i_account_balance_wallet, "Within budget", 18.dp) }
            if (tab == Tab.MARKET) Chip(bids, { bids = !bids }) { Sym(R.drawable.i_gavel, "My bids", 18.dp) }
        }
        val list = rememberLazyListState()
        LazyColumn(Modifier.fillMaxSize(), list, PaddingValues(top = 4.dp, bottom = 24.dp)) {
            if (snapshot.gaps > 0) item { Problem("${snapshot.gaps} requests failed, some scores are rough", Modifier.padding(EDGE, 0.dp, EDGE, 8.dp)) }
            if (shown.isEmpty()) item {
                if (source.isEmpty()) Notice(if (tab == Tab.MARKET) "The market is empty" else "No players yet", R.drawable.i_storefront)
                else Notice("Nobody matches", R.drawable.i_search, "Clear filters") { position = null; affordable = false; bids = false; watched = false; query = "" }
            }
            players(
                shown, owner = { id -> history?.owners?.get(id)?.takeIf { !it.me }?.name },
                detail = when (sort) {
                    Sort.POINTS -> { it -> Fact(R.drawable.i_bar_chart, "${it.player.averagePoints}", "${it.player.averagePoints} points on average") }
                    Sort.FORECAST -> { it -> forecasts[it.player.id]?.let { f -> Fact(R.drawable.i_insights, change(f.change), "Value ${change(f.change)} expected in ${ValueModel.HORIZON} evenings", gain(f.change > 0)) } }
                    else -> null
                },
                onOpen = onOpen,
            )
        }
        // A new order is read from its top, not from wherever the old one was scrolled to.
        var last by rememberSaveable { mutableStateOf(sort) }
        LaunchedEffect(sort) { if (sort != last) { last = sort; list.scrollToItem(0) } }
    }
}

@Composable
internal fun SearchField(query: String, modifier: Modifier = Modifier, onChange: (String) -> Unit) = TextField(
    query, onChange, modifier.fillMaxWidth(), singleLine = true, shape = RoundedCornerShape(16.dp), textStyle = MaterialTheme.typography.bodyLarge,
    placeholder = { Text("Search players", style = MaterialTheme.typography.bodyLarge) }, leadingIcon = { Sym(R.drawable.i_search, null, 22.dp) },
    trailingIcon = if (query.isEmpty()) null else { { IconButton({ onChange("") }) { Sym(R.drawable.i_close, "Clear", 20.dp) } } }, colors = fieldColours(),
)

/** Fields are filled like cards and have no line under them. */
@Composable
internal fun fieldColours() = TextFieldDefaults.colors(
    focusedContainerColor = MaterialTheme.colorScheme.surfaceContainer, unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainer,
    disabledContainerColor = MaterialTheme.colorScheme.surfaceContainer,
    focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent, disabledIndicatorColor = Color.Transparent,
)

@Composable
private fun SortChip(sort: Sort, tab: Tab, forecasts: Boolean, onSort: (Sort) -> Unit) {
    var open by remember { mutableStateOf(false) }
    Box {
        Chip(false, { open = true }, role = Role.DropdownList) {
            Sym(R.drawable.i_swap_vert, "Order", 18.dp)
            Text(sort.label)
        }
        DropdownMenu(open, { open = false }, containerColor = thumb) {
            Sort.entries.filter { (it != Sort.ENDING && (it != Sort.FORECAST || forecasts)) || (tab == Tab.MARKET && it == Sort.ENDING) }.forEach {
                DropdownMenuItem(
                    { Text(it.label, style = MaterialTheme.typography.bodyLarge) }, { open = false; onSort(it) },
                    trailingIcon = { if (it == sort) Sym(R.drawable.i_check, "Chosen", 20.dp, MaterialTheme.colorScheme.primary) },
                )
            }
        }
    }
}

/** The league, the money, and one button for everything that is not about football. */
@Composable
private fun Header(state: UiState, model: ScoutViewModel, onPage: (Page) -> Unit) {
    var settings by rememberSaveable { mutableStateOf(false) }
    Row(
        Modifier.background(MaterialTheme.colorScheme.background).statusBarsPadding().fillMaxWidth().heightIn(min = 60.dp).padding(start = EDGE + 4.dp, end = 4.dp),
        Arrangement.spacedBy(4.dp), Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            BasicText(
                state.league?.name ?: "KickScout", Modifier.semantics { heading() }, MaterialTheme.typography.headlineSmall.copy(MaterialTheme.colorScheme.onSurface), maxLines = 1,
                overflow = TextOverflow.Ellipsis, autoSize = TextAutoSize.StepBased(12.sp, MaterialTheme.typography.headlineSmall.fontSize, 0.5.sp),
            )
            if (state.snapshot != null && !state.fresh) Text(
                "Updated ${span(Duration.between(state.snapshot.loadedAt, clock.instant()))} ago", color = quiet, style = MaterialTheme.typography.labelMedium, maxLines = 1,
            )
        }
        state.snapshot?.budget?.let {
            val colour = if (it.budget < 0) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface
            Box(Modifier.clip(CircleShape).background(MaterialTheme.colorScheme.surfaceContainer).padding(12.dp, 8.dp)) {
                Fact(R.drawable.i_account_balance_wallet, " ${money(it.budget)}", "Budget ${money(it.budget)}", colour, MaterialTheme.typography.labelLarge)
            }
        }
        IconButton({ settings = true }) { Sym(R.drawable.i_settings, "Settings", 24.dp) }
    }
    if (settings) Sheet({ settings = false }) { SettingsSheet(state, model, { settings = false; onPage(it) }) { settings = false } }
}

@Composable
private fun SettingsSheet(state: UiState, model: ScoutViewModel, onPage: (Page) -> Unit, onClose: () -> Unit) {
    val allow = askToNotify { model.setAlerts(true) }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(bottom = 24.dp)) {
        Text("Settings", Modifier.padding(EDGE + 4.dp, 0.dp, EDGE, 16.dp), style = MaterialTheme.typography.headlineSmall)
        state.leagues.forEachIndexed { i, league ->
            Slice(i, state.leagues.size, { onClose(); if (league.id != state.league?.id) model.choose(league) }, 52.dp) {
                Sym(R.drawable.i_emoji_events, null, 24.dp, quiet)
                Text(league.name, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (league.id == state.league?.id) Sym(R.drawable.i_check, "Chosen", 22.dp, MaterialTheme.colorScheme.primary)
            }
        }
        Spacer(Modifier.height(16.dp))
        Slice(0, 3, { if (state.alerts) model.setAlerts(false) else allow() }, 52.dp) {
            Sym(R.drawable.i_notifications_none, null, 24.dp, quiet)
            Column(Modifier.weight(1f)) {
                Text("Alerts", style = MaterialTheme.typography.titleMedium)
                Text("New offers, top and watchlist players, line-up before kick-off", color = quiet, style = MaterialTheme.typography.bodySmall)
            }
            Switch(state.alerts, null)
        }
        Slice(1, 3, { model.refresh(); onClose() }, 52.dp) {
            Sym(R.drawable.i_refresh, null, 24.dp, quiet)
            Text("Refresh", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
            state.snapshot?.let { Duration.between(it.loadedAt, clock.instant()).let { age -> Text(if (age.toMinutes() < 1) "Just now" else "${span(age)} ago", color = quiet) } }
        }
        Slice(2, 3, { onPage(Page.CHECK) }, 52.dp) {
            Sym(R.drawable.i_insights, null, 24.dp, quiet)
            Text("Score check", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
            Sym(R.drawable.i_chevron_right, null, 22.dp, quiet)
        }
        Spacer(Modifier.height(16.dp))
        Slice(0, 1, { onClose(); model.logout() }) {
            Sym(R.drawable.i_logout, null, 24.dp, MaterialTheme.colorScheme.error)
            Text("Log out", style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.error)
        }
    }
}

/** Android 13 asks the user first; without a yes [then] would be promised and never heard. */
@Composable
internal fun askToNotify(then: () -> Unit): () -> Unit {
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted -> if (granted) then() }
    return { if (Build.VERSION.SDK_INT >= 33) launcher.launch(Manifest.permission.POST_NOTIFICATIONS) else then() }
}

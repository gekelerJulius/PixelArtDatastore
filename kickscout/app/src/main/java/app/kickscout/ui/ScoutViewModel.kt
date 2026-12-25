package app.kickscout.ui

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import app.kickscout.data.AuthException
import app.kickscout.data.HistoryReader
import app.kickscout.data.KickbaseApi
import app.kickscout.data.LeagueDto
import app.kickscout.data.LeagueHistory
import app.kickscout.data.Learned
import app.kickscout.data.Learner
import app.kickscout.data.Live
import app.kickscout.data.LiveReader
import app.kickscout.data.PlayerPage
import app.kickscout.data.RefusedException
import app.kickscout.data.Scout
import app.kickscout.data.Snapshot
import app.kickscout.data.SnapshotCache
import app.kickscout.data.UncertainException
import app.kickscout.score.Forecast
import java.io.IOException
import java.io.InterruptedIOException
import java.net.SocketException
import java.net.UnknownHostException
import javax.net.ssl.SSLException
import java.time.Clock
import java.time.Duration
import java.time.Instant
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class UiState(
    val loggedIn: Boolean,
    val busy: Boolean = false,
    val error: String? = null,
    val leagues: List<LeagueDto> = emptyList(),
    val league: LeagueDto? = null,
    val snapshot: Snapshot? = null,
    /** False while [snapshot] is the one saved last time: good to look at, too old to trade on. */
    val fresh: Boolean = false,
    val history: LeagueHistory? = null,
    /** What the history is up to while there is none, or why there is none. */
    val historyNote: String? = null,
    /** The open player page; its content follows once loaded. */
    val open: String? = null,
    val page: PlayerPage? = null,
    /** A bid or a sale is on its way. */
    val trading: Boolean = false,
    /** Outcome of the last trade, shown once. */
    val message: String? = null,
    val alerts: Boolean = false,
    val reminders: Set<String> = emptySet(),
    /** What the check against past matchdays found, once the user has run it. */
    val learned: Learned? = null,
    /** Players read and players in all while that check runs. */
    val learning: Pair<Int, Int>? = null,
    /** Player id to where his value is heading. */
    val forecasts: Map<String, Forecast> = emptyMap(),
    val live: Live? = null,
    val liveError: String? = null,
)

/** What went wrong, without the host names and sockets that the network's own messages are about. */
private fun IOException.plainly() = when (this) {
    is UnknownHostException, is SocketException, is InterruptedIOException, is SSLException -> "No connection to Kickbase"
    else -> message ?: "No connection to Kickbase"
}

/** What the view model needs from the phone, so that tests can run it without one. */
interface Settings {
    var league: String?
    var alerts: Boolean
    /** Players whose auction the user wants to be reminded of. */
    val reminders: Set<String>
    /** Without [ends] the reminder is dropped. */
    fun remind(player: String, name: String, ends: Instant?)
}

/** A change to the user's team that Kickbase is asked for. */
sealed interface Trade {
    data class Bid(val player: String, val price: Long) : Trade
    data class WithdrawBid(val player: String, val offer: String) : Trade
    data class ListForSale(val player: String, val price: Long) : Trade
    data class Unlist(val player: String) : Trade
    data class QuickSell(val player: String) : Trade
    data class Accept(val player: String, val offer: String) : Trade
    data class Decline(val player: String, val offer: String) : Trade
    data class SetLineup(val formation: String, val players: List<String>) : Trade
}

class ScoutViewModel(
    private val api: KickbaseApi,
    private val scout: Scout,
    private val reader: HistoryReader,
    private val cache: SnapshotCache,
    private val settings: Settings,
    private val learner: Learner,
    private val clock: Clock = Clock.systemUTC(),
) : ViewModel() {
    var state by mutableStateOf(UiState(loggedIn = api.session != null, alerts = settings.alerts, reminders = settings.reminders))
        private set
    private var job: Job? = null
    private var historyJob: Job? = null
    private var pageJob: Job? = null
    private var forecastJob: Job? = null
    private var learnJob: Job? = null
    private val liveReader = LiveReader(api, clock)

    init {
        if (state.loggedIn) work {
            settings.league?.let { showSaved(it) }
            load()
        }
    }

    fun login(email: String, password: String) = work {
        api.login(email, password)
        state = state.copy(loggedIn = true)
        load()
    }

    fun refresh() {
        if (!state.trading) work { load() }
    }

    /** Coming back to the app: the market has moved on, the clubs and match histories hardly have. */
    fun resumed() {
        val snapshot = state.snapshot ?: return
        if (state.busy || state.trading || !state.loggedIn) return
        val now = clock.instant()
        if (state.fresh && Duration.between(snapshot.loadedAt, now) < Duration.ofMinutes(2)) return
        val recent = Duration.between(Instant.ofEpochMilli(snapshot.clubs.loadedAt), now) < Duration.ofHours(1)
        work { if (recent) show(scout.load(snapshot.league, snapshot)) else load() }
    }

    fun setAlerts(on: Boolean) {
        settings.alerts = on
        state = state.copy(alerts = on)
    }

    fun choose(league: LeagueDto) {
        if (state.trading) return
        settings.league = league.id
        historyJob?.cancel()
        learnJob?.cancel()
        forecastJob?.cancel()
        state = state.copy(
            league = league, snapshot = null, fresh = false, history = null, historyNote = null,
            learned = null, learning = null, forecasts = emptyMap(), live = null, liveError = null,
        )
        work {
            showSaved(league.id)
            load()
        }
    }

    fun logout() {
        listOf(job, historyJob, pageJob, forecastJob, learnJob).forEach { it?.cancel() }
        api.logout()
        cache.forget((state.leagues.map { it.id } + listOfNotNull(settings.league)).distinct())
        settings.league = null
        setAlerts(false)
        settings.reminders.forEach { settings.remind(it, "", null) }
        state = UiState(loggedIn = false)
    }

    fun open(player: String) {
        val snapshot = state.snapshot ?: return
        state = state.copy(open = player, page = null)
        pageJob?.cancel()
        pageJob = viewModelScope.launch {
            guarded {
                val page = scout.page(snapshot, player)
                val forecast = withContext(Dispatchers.Default) { learner.forecast(snapshot.league.competitionId, page) }
                state = state.copy(page = page, forecasts = if (forecast == null) state.forecasts else state.forecasts + (player to forecast))
                complete(snapshot, player)
            }
        }
    }

    private var waiting: String? = null

    /** From a notification, which can arrive before there is anything to show. */
    fun openWhenReady(player: String) {
        if (state.snapshot != null) open(player) else waiting = player
    }

    private fun openWaiting() {
        waiting?.let { waiting = null; open(it) }
    }

    fun remind(player: String, on: Boolean) {
        val candidate = state.snapshot?.candidates?.find { it.player.id == player } ?: return
        settings.remind(player, candidate.player.name, candidate.listing?.expiresAt?.takeIf { on })
        state = state.copy(reminders = settings.reminders, message = if (on) "Reminder set, 15 minutes before the end" else "Reminder off")
    }

    /** Turns estimated scores into full ones, for a fair comparison. */
    fun complete(players: List<String>) {
        viewModelScope.launch { guarded { state.snapshot?.let { snapshot -> players.forEach { complete(snapshot, it) } } } }
    }

    private suspend fun complete(snapshot: Snapshot, player: String) {
        // Players outside the market and the squad only have an estimate until someone looks.
        val candidate = state.snapshot?.candidates?.find { it.player.id == player } ?: return
        if (!candidate.card.estimated) return
        val full = scout.complete(snapshot, candidate).candidates.first { it.player.id == player }
        // Into the current snapshot: a refresh may have replaced the one this started from.
        state = state.copy(
            snapshot = state.snapshot?.let { now -> now.copy(candidates = now.candidates.map { if (it.player.id == player && it.card.estimated) full else it }) },
        )
    }

    fun close() {
        pageJob?.cancel()
        state = state.copy(open = null, page = null)
    }

    fun messageShown() {
        state = state.copy(message = null)
    }

    fun watch(player: String, on: Boolean) {
        val league = state.league ?: return
        viewModelScope.launch {
            guarded {
                api.watch(league.id, player, on)
                state = state.copy(
                    snapshot = state.snapshot?.let { it.copy(watched = if (on) it.watched + player else it.watched - player) },
                )
            }
        }
    }

    fun trade(trade: Trade) {
        val league = state.league ?: return
        if (state.trading || !state.fresh) return
        job?.cancel()
        state = state.copy(trading = true, busy = true, error = null)
        job = viewModelScope.launch {
            val sent = guarded {
                // Leaving the app must not cut a request in half: then nobody would know its outcome.
                withContext(NonCancellable) { send(league.id, trade) }
                state = state.copy(message = done(trade))
            }
            // Even after a failure: an uncertain one is settled by looking.
            if (state.loggedIn) {
                val fresh = guarded { show(scout.load(league, state.snapshot), learn = sent) }
                // Not known to be current any more, so nothing further may be based on it.
                if (!fresh) state = state.copy(fresh = false)
            }
            state = state.copy(trading = false, busy = false)
        }
    }

    private suspend fun send(league: String, trade: Trade) = when (trade) {
        is Trade.Bid -> api.bid(league, trade.player, trade.price)
        is Trade.WithdrawBid -> api.withdrawBid(league, trade.player, trade.offer)
        is Trade.ListForSale -> api.list(league, trade.player, trade.price)
        is Trade.Unlist -> api.unlist(league, trade.player)
        is Trade.QuickSell -> api.quickSell(league, trade.player)
        is Trade.Accept -> api.acceptOffer(league, trade.player, trade.offer)
        is Trade.Decline -> api.declineOffer(league, trade.player, trade.offer)
        is Trade.SetLineup -> api.setLineup(league, trade.formation, trade.players)
    }

    private fun done(trade: Trade) = when (trade) {
        is Trade.Bid -> "Bid placed: ${money(trade.price)}"
        is Trade.WithdrawBid -> "Bid withdrawn"
        is Trade.ListForSale -> "Listed for ${money(trade.price)}"
        is Trade.Unlist -> "Taken off the market"
        is Trade.QuickSell -> "Sold to Kickbase"
        is Trade.Accept -> "Offer accepted"
        is Trade.Decline -> "Offer declined"
        is Trade.SetLineup -> "Line-up saved in Kickbase"
    }

    private suspend fun load() {
        val leagues = api.leagues()
        val wanted = state.league?.id ?: settings.league
        val league = leagues.find { it.id == wanted } ?: leagues.firstOrNull()
        state = state.copy(leagues = leagues, league = league)
        if (league == null) throw IOException("No classic Kickbase league with a transfer market on this account.")
        settings.league = league.id
        show(scout.load(league))
    }

    private suspend fun show(snapshot: Snapshot, learn: Boolean = true) {
        state = state.copy(snapshot = snapshot, fresh = true, reminders = settings.reminders, learned = learner.report(snapshot.league.competitionId))
        openWaiting()
        cache.write(snapshot)
        forecast()
        if (learn) learn()
    }

    private suspend fun showSaved(league: String) {
        // Another account may have used this phone for the same league.
        val saved = cache.read(league)?.takeIf { it.userId == api.session?.userId } ?: return
        val snapshot = withContext(Dispatchers.Default) { scout.assemble(saved) }
        state = state.copy(league = saved.league, snapshot = snapshot, fresh = false, learned = learner.report(saved.league.competitionId))
        openWaiting()
    }

    private fun forecast() {
        val snapshot = state.snapshot ?: return
        forecastJob?.cancel()
        forecastJob = viewModelScope.launch {
            guarded {
                // Not inside the copy: `state` there is read before the wait, and writing it back undoes what happened since.
                val forecasts = learner.forecasts(snapshot)
                state = state.copy(forecasts = state.forecasts + forecasts)
            }
        }
    }

    /** Checks score and value forecast against the past, and scores everyone again if that found better weights. */
    fun checkAgainstPast() {
        val snapshot = state.snapshot ?: return
        if (learnJob?.isActive == true || !state.fresh) return
        state = state.copy(learning = 0 to snapshot.candidates.size)
        learnJob = viewModelScope.launch {
            guarded {
                val learned = learner.learn(snapshot) { done, all ->
                    viewModelScope.launch { if (state.learning != null) state = state.copy(learning = done to all) }
                }
                // The market may have been read again in the meantime.
                val now = state.snapshot ?: snapshot
                val scored = withContext(Dispatchers.Default) { scout.assemble(now.saved) }
                state = state.copy(learned = learned, snapshot = if (state.snapshot === now) scored else state.snapshot)
                forecast()
            }
            state = state.copy(learning = null)
        }
    }

    /** Returns once done, so that whoever shows the matchday decides how often it is worth asking. */
    suspend fun readLive() = viewModelScope.launch {
        val league = state.league ?: return@launch
        try {
            val live = liveReader.read(league)
            if (state.league?.id == league.id) state = state.copy(live = live, liveError = null)
        } catch (e: AuthException) {
            state = UiState(loggedIn = false, error = e.message, alerts = settings.alerts)
        } catch (e: IOException) {
            state = state.copy(liveError = e.plainly())
        }
    }.join()

    /** In the background: the lists are useful without it, and the first time it takes a while. */
    private fun learn() {
        val snapshot = state.snapshot ?: return
        historyJob?.cancel()
        historyJob = viewModelScope.launch {
            if (state.history == null) state = state.copy(historyNote = "Reading your league's past transfers…")
            try {
                val history = reader.read(snapshot) { done, all ->
                    viewModelScope.launch {
                        if (state.history == null) state = state.copy(historyNote = "Reading your league's past transfers: $done of $all players")
                    }
                }
                state = state.copy(history = history, historyNote = null)
            } catch (e: AuthException) {
                state = UiState(loggedIn = false, error = e.message, alerts = settings.alerts)
            } catch (e: IOException) {
                state = state.copy(historyNote = "Could not read the past transfers: ${e.plainly()}")
            }
        }
    }

    /** One job at a time; a new one replaces the old, so a slow answer never overwrites a newer choice. */
    private fun work(block: suspend () -> Unit) {
        job?.cancel()
        state = state.copy(busy = true, error = null)
        job = viewModelScope.launch {
            guarded(block)
            state = state.copy(busy = false)
        }
    }

    private suspend fun guarded(block: suspend () -> Unit): Boolean {
        try {
            block()
            return true
        } catch (e: AuthException) {
            state = if (state.loggedIn) UiState(loggedIn = false, error = e.message, alerts = settings.alerts) else state.copy(error = e.message)
        } catch (e: RefusedException) {
            state = state.copy(message = "Not done: ${e.message}")
        } catch (e: UncertainException) {
            state = state.copy(message = e.message)
        } catch (e: IOException) {
            state = state.copy(error = e.plainly())
        }
        return false
    }
}

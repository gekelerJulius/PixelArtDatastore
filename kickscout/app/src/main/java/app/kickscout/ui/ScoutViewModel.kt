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
import app.kickscout.data.PlayerPage
import app.kickscout.data.RefusedException
import app.kickscout.data.Scout
import app.kickscout.data.Snapshot
import app.kickscout.data.UncertainException
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException

data class UiState(
    val loggedIn: Boolean,
    val busy: Boolean = false,
    val error: String? = null,
    val leagues: List<LeagueDto> = emptyList(),
    val league: LeagueDto? = null,
    val snapshot: Snapshot? = null,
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
)

sealed interface Trade {
    val player: String

    data class Bid(override val player: String, val price: Long) : Trade
    data class WithdrawBid(override val player: String, val offer: String) : Trade
    data class ListForSale(override val player: String, val price: Long) : Trade
    data class Unlist(override val player: String) : Trade
    data class QuickSell(override val player: String) : Trade
    data class Accept(override val player: String, val offer: String) : Trade
    data class Decline(override val player: String, val offer: String) : Trade
}

class ScoutViewModel(
    private val api: KickbaseApi,
    private val scout: Scout,
    private val reader: HistoryReader,
    private val savedLeague: () -> String?,
    private val saveLeague: (String) -> Unit,
) : ViewModel() {
    var state by mutableStateOf(UiState(loggedIn = api.session != null))
        private set
    private var job: Job? = null
    private var historyJob: Job? = null
    private var pageJob: Job? = null

    init {
        if (state.loggedIn) refresh()
    }

    fun login(email: String, password: String) = work {
        api.login(email, password)
        state = state.copy(loggedIn = true)
        load()
    }

    fun refresh() {
        if (!state.trading) work { load() }
    }

    fun choose(league: LeagueDto) {
        if (state.trading) return
        saveLeague(league.id)
        historyJob?.cancel()
        state = state.copy(league = league, snapshot = null, history = null, historyNote = null)
        refresh()
    }

    fun logout() {
        listOf(job, historyJob, pageJob).forEach { it?.cancel() }
        api.logout()
        state = UiState(loggedIn = false)
    }

    fun open(player: String) {
        val snapshot = state.snapshot ?: return
        state = state.copy(open = player, page = null)
        pageJob?.cancel()
        pageJob = viewModelScope.launch {
            guarded {
                state = state.copy(page = scout.page(snapshot, player))
                // Players outside the market and the squad only have an estimate until someone looks.
                val candidate = state.snapshot?.candidates?.find { it.player.id == player } ?: return@guarded
                if (candidate.card.estimated) {
                    val full = scout.complete(snapshot, candidate).candidates.first { it.player.id == player }
                    // Into the current snapshot: a refresh may have replaced the one this started from.
                    state = state.copy(
                        snapshot = state.snapshot?.let { now ->
                            now.copy(candidates = now.candidates.map { if (it.player.id == player && it.card.estimated) full else it })
                        },
                    )
                }
            }
        }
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
        if (state.trading) return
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
                val fresh = guarded { state = state.copy(snapshot = scout.load(league, state.snapshot)) }
                if (sent && fresh) learn()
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
    }

    private fun done(trade: Trade) = when (trade) {
        is Trade.Bid -> "Bid placed: ${money(trade.price)}"
        is Trade.WithdrawBid -> "Bid withdrawn"
        is Trade.ListForSale -> "Listed for ${money(trade.price)}"
        is Trade.Unlist -> "Taken off the market"
        is Trade.QuickSell -> "Sold to Kickbase"
        is Trade.Accept -> "Offer accepted"
        is Trade.Decline -> "Offer declined"
    }

    private suspend fun load() {
        val leagues = api.leagues()
        val wanted = state.league?.id ?: savedLeague()
        val league = leagues.find { it.id == wanted } ?: leagues.firstOrNull()
        state = state.copy(leagues = leagues, league = league)
        if (league == null) throw IOException("No classic Kickbase league with a transfer market on this account.")
        state = state.copy(snapshot = scout.load(league))
        learn()
    }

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
                state = UiState(loggedIn = false, error = e.message)
            } catch (e: IOException) {
                state = state.copy(historyNote = "Could not read the past transfers: ${e.message}")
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
            state = if (state.loggedIn) UiState(loggedIn = false, error = e.message) else state.copy(error = e.message)
        } catch (e: RefusedException) {
            state = state.copy(message = "Not done: ${e.message}")
        } catch (e: UncertainException) {
            state = state.copy(message = e.message)
        } catch (e: IOException) {
            state = state.copy(error = e.message ?: "No connection to Kickbase.")
        }
        return false
    }
}

package app.kickscout.ui

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import app.kickscout.data.AuthException
import app.kickscout.data.Candidate
import app.kickscout.data.KickbaseApi
import app.kickscout.data.LeagueDto
import app.kickscout.data.Scout
import app.kickscout.data.Snapshot
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.io.IOException

data class UiState(
    val loggedIn: Boolean,
    val busy: Boolean = false,
    val error: String? = null,
    val leagues: List<LeagueDto> = emptyList(),
    val league: LeagueDto? = null,
    val snapshot: Snapshot? = null,
)

class ScoutViewModel(
    private val api: KickbaseApi,
    private val scout: Scout,
    private val savedLeague: () -> String?,
    private val saveLeague: (String) -> Unit,
) : ViewModel() {
    var state by mutableStateOf(UiState(loggedIn = api.session != null))
        private set
    private var job: Job? = null

    init {
        if (state.loggedIn) refresh()
    }

    fun login(email: String, password: String) = work {
        api.login(email, password)
        state = state.copy(loggedIn = true)
        load()
    }

    fun refresh() = work { load() }

    fun choose(league: LeagueDto) {
        saveLeague(league.id)
        state = state.copy(league = league, snapshot = null)
        refresh()
    }

    fun logout() {
        job?.cancel()
        api.logout()
        state = UiState(loggedIn = false)
    }

    /** Players outside the market and the squad are listed with an estimate until someone looks. */
    fun complete(candidate: Candidate) {
        val snapshot = state.snapshot ?: return
        if (!candidate.card.estimated || state.busy) return
        work { state = state.copy(snapshot = scout.complete(snapshot, candidate)) }
    }

    private suspend fun load() {
        val leagues = api.leagues()
        val wanted = state.league?.id ?: savedLeague()
        val league = leagues.find { it.id == wanted } ?: leagues.firstOrNull()
        state = state.copy(leagues = leagues, league = league)
        if (league == null) throw IOException("No classic Kickbase league with a transfer market on this account.")
        state = state.copy(snapshot = scout.load(league))
    }

    /** One job at a time; a new one replaces the old, so a slow answer never overwrites a newer choice. */
    private fun work(block: suspend () -> Unit) {
        job?.cancel()
        state = state.copy(busy = true, error = null)
        job = viewModelScope.launch {
            val error = try {
                block()
                null
            } catch (e: AuthException) {
                if (state.loggedIn) state = UiState(loggedIn = false)
                e.message
            } catch (e: IOException) {
                e.message ?: "No connection to Kickbase."
            }
            state = state.copy(busy = false, error = error)
        }
    }
}

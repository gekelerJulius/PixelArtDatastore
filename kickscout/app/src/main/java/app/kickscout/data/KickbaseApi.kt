package app.kickscout.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import okhttp3.ConnectionPool
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.coroutines.executeAsync
import java.io.IOException
import java.util.concurrent.TimeUnit

data class Session(val token: String, val refreshToken: String?, val userId: String)

interface SessionStore {
    fun load(): Session?
    fun save(session: Session?)
}

/** The login was refused, or the stored one is no longer accepted. */
class AuthException(message: String) : Exception(message)

/** Kickbase refused a bid or a sale; the message is its own explanation. */
class RefusedException(message: String) : Exception(message)

/** The connection broke after a bid or a sale was sent, so nobody knows whether it counted. */
class UncertainException : Exception("The connection broke. Check below whether it went through before trying again.")

class KickbaseApi(
    private val store: SessionStore,
    private val baseUrl: HttpUrl = "https://api.kickbase.com/".toHttpUrl(),
    private val language: String = "en",
) {
    val json = Json { ignoreUnknownKeys = true; isLenient = true; coerceInputValues = true }

    private val http = OkHttpClient.Builder().callTimeout(30, TimeUnit.SECONDS).build()

    // A write must reach Kickbase at most once. OkHttp resends quietly when a pooled connection turns
    // out to be dead, so writes get neither that nor a pooled connection.
    private val writer = http.newBuilder().retryOnConnectionFailure(false)
        .connectionPool(ConnectionPool(0, 1, TimeUnit.SECONDS)).build()

    // One refresh is ~100 requests. Unlimited, they would land on an unofficial API as one burst.
    private val slots = Semaphore(8)
    private val refreshLock = Mutex()

    @Volatile var session: Session? = store.load()
        private set

    suspend fun login(email: String, password: String) {
        val body = LoginRequest(email.trim(), password, ext = true, loy = false, rep = emptyMap())
        val (code, text) = send(post("v4/user/login", json.encodeToString(LoginRequest.serializer(), body)))
        if (code >= 500 || code == 429) throw IOException("Kickbase has a problem right now (error $code)")
        val answer = if (code < 400) decodeLogin(text) else null
        if (answer == null || answer.token.isEmpty()) {
            throw AuthException(answer?.errorMessage ?: "Kickbase did not accept this email and password.")
        }
        remember(Session(answer.token, answer.refreshToken, answer.user?.id.orEmpty()))
    }

    fun logout() = remember(null)

    suspend fun leagues() = get("v4/leagues/selection", LeaguesDto.serializer()).items.filter { it.gameMode in 1..2 }
    suspend fun budget(league: String) = get("v4/leagues/$league/me/budget", BudgetDto.serializer())
    suspend fun market(league: String) = get("v4/leagues/$league/market", MarketDto.serializer()).items
    suspend fun squad(league: String) = get("v4/leagues/$league/squad", SquadDto.serializer()).items
    suspend fun table(competition: String) = get("v4/competitions/$competition/table", TableDto.serializer()).items
    suspend fun matchdays(competition: String) = get("v4/competitions/$competition/matchdays", MatchdaysDto.serializer())
    suspend fun matches(competition: String) = matchdays(competition).days.flatMap { it.matches }
    suspend fun team(competition: String, team: String, league: String) =
        get("v4/competitions/$competition/teams/$team/teamprofile?leagueId=$league", TeamDto.serializer())
    suspend fun player(league: String, player: String) =
        get("v4/leagues/$league/players/$player", PlayerDto.serializer())
    suspend fun performance(competition: String, player: String) =
        get("v4/competitions/$competition/players/$player/performance", PerformanceDto.serializer())
    suspend fun valueHistory(competition: String, player: String, days: Int = 92) =
        get("v4/competitions/$competition/players/$player/marketvalue/$days", ValueHistoryDto.serializer()).points
    suspend fun playerTransfers(league: String, player: String) =
        get("v4/leagues/$league/players/$player/transferHistory?start=0", PlayerTransfersDto.serializer()).items
    suspend fun watchlist(league: String) =
        get("v4/leagues/$league/scoutedplayers", WatchlistDto.serializer()).items.map { it.id }.toSet()
    suspend fun overview(league: String) =
        get("v4/leagues/$league/overview?includeManagersAndBattles=true", OverviewDto.serializer())
    suspend fun ranking(league: String, day: Int? = null) =
        get("v4/leagues/$league/ranking" + day?.let { "?dayNumber=$it" }.orEmpty(), RankingDto.serializer()).users
    suspend fun teamCenter(league: String, manager: String, day: Int) =
        get("v4/leagues/$league/users/$manager/teamcenter?dayNumber=$day", TeamCenterDto.serializer())
    suspend fun managerTransfers(league: String, manager: String, start: Int) =
        get("v4/leagues/$league/managers/$manager/transfer?start=$start", ManagerTransfersDto.serializer()).items

    suspend fun managerSquad(league: String, manager: String) =
        get("v4/leagues/$league/managers/$manager/squad", ManagerSquadDto.serializer()).items.map { it.id }

    // --- Everything below changes the user's account. The calls are the ones Kickbase's web client makes. ---

    /** Also replaces an earlier bid of the user's on the same player. */
    suspend fun bid(league: String, player: String, price: Long) =
        write("POST", "v4/leagues/$league/market/$player/offers", json.encodeToString(BidRequest.serializer(), BidRequest(price)))
    suspend fun withdrawBid(league: String, player: String, offer: String) =
        write("DELETE", "v4/leagues/$league/market/$player/offers/$offer")
    suspend fun list(league: String, player: String, price: Long) =
        write("POST", "v4/leagues/$league/market", json.encodeToString(ListingRequest.serializer(), ListingRequest(player, price)))
    suspend fun unlist(league: String, player: String) = write("DELETE", "v4/leagues/$league/market/$player")
    /**
     * Sells to Kickbase for the market value, at once and for good. The community docs describe this
     * call as listing the player; the web client makes it from "Quicksell ... This can't be reverted".
     */
    suspend fun quickSell(league: String, player: String) = write("POST", "v4/leagues/$league/market/$player/sell")
    suspend fun acceptOffer(league: String, player: String, offer: String) =
        write("POST", "v4/leagues/$league/market/$player/offers/$offer/accept")
    suspend fun declineOffer(league: String, player: String, offer: String) =
        write("POST", "v4/leagues/$league/market/$player/offers/$offer/decline")
    /** Replaces the whole line-up. */
    suspend fun setLineup(league: String, formation: String, players: List<String>) =
        write("POST", "v4/leagues/$league/lineup", json.encodeToString(LineupRequest.serializer(), LineupRequest(formation, players)))
    suspend fun watch(league: String, player: String, on: Boolean) =
        write(if (on) "POST" else "DELETE", "v4/leagues/$league/scoutedplayers/$player")

    /** Sent once. Only a refused login is followed by a second attempt: then the first did nothing. */
    private suspend fun write(method: String, path: String, body: String? = null) {
        var refreshed = false
        while (true) {
            val current = session ?: throw AuthException("Please log in.")
            val payload = if (method == "POST") (body ?: "").toRequestBody("application/json".toMediaType()) else null
            val request = Request.Builder().url(resolve(path)).method(method, payload)
                .header("Authorization", "Bearer ${current.token}").header("Accept-Language", language).build()
            val (code, text) = try {
                send(request, writer)
            } catch (_: IOException) {
                throw UncertainException()
            }
            if ((code == 401 || code == 403) && !refreshed) {
                refresh(current)
                refreshed = true
                continue
            }
            val answer = try { json.decodeFromString(LoginResponse.serializer(), text) } catch (_: SerializationException) { null }
            when {
                code == 401 -> { remember(null); throw AuthException("Your Kickbase login has expired.") }
                code >= 500 -> throw UncertainException()
                code >= 400 || answer?.error != null ->
                    throw RefusedException(answer?.errorMessage ?: "Kickbase refused this (HTTP $code).")
                else -> return
            }
        }
    }

    private suspend fun <T> get(path: String, serializer: kotlinx.serialization.KSerializer<T>): T {
        var refreshed = false
        var attempt = 0
        while (true) {
            val current = session ?: throw AuthException("Please log in.")
            val request = Request.Builder().url(resolve(path))
                .header("Authorization", "Bearer ${current.token}").header("Accept-Language", language).build()
            val (code, text) = send(request)
            when {
                code == 200 -> return try {
                    json.decodeFromString(serializer, text)
                } catch (e: SerializationException) {
                    throw IOException("Unexpected answer from ${path.substringBefore('?')}", e)
                }
                // An expired token is a 403 here as often as a 401; the web client treats both alike.
                (code == 401 || code == 403) && !refreshed -> { refresh(current); refreshed = true }
                // Still a 403 with a fresh token: this one resource is off limits, the login is fine.
                code == 401 -> { remember(null); throw AuthException("Your Kickbase login has expired.") }
                (code == 429 || code >= 500) && attempt < 2 -> delay(700L shl attempt++)
                else -> throw IOException("Kickbase has a problem right now (error $code)")
            }
        }
    }

    /** [stale] is the session that was refused: of eight parallel failures only the first may refresh. */
    private suspend fun refresh(stale: Session) = refreshLock.withLock {
        if (session !== stale) {
            if (session == null) throw AuthException("Your Kickbase login has expired.")
            return@withLock
        }
        val token = stale.refreshToken
        val body = token?.let { json.encodeToString(RefreshRequest.serializer(), RefreshRequest(it)) }
        val (code, text) = if (body == null) 401 to "" else send(post("v4/user/refreshtokens", body))
        if (code >= 500 || code == 429) throw IOException("Kickbase has a problem right now (error $code)")
        val answer = if (code < 400) decodeLogin(text) else null
        if (answer == null || answer.token.isEmpty()) {
            remember(null)
            throw AuthException("Your Kickbase login has expired.")
        }
        remember(stale.copy(token = answer.token, refreshToken = answer.refreshToken ?: token))
    }

    private fun remember(new: Session?) {
        session = new
        store.save(new)
    }

    private fun decodeLogin(text: String): LoginResponse = try {
        json.decodeFromString(LoginResponse.serializer(), text)
    } catch (e: SerializationException) {
        throw IOException("Unexpected answer from the Kickbase login", e)
    }

    private fun resolve(path: String) = requireNotNull(baseUrl.resolve(path))
    private fun post(path: String, body: String) =
        Request.Builder().url(resolve(path)).post(body.toRequestBody("application/json".toMediaType())).build()

    private suspend fun send(request: Request, client: OkHttpClient = http): Pair<Int, String> = slots.withPermit {
        client.newCall(request).executeAsync().use { withContext(Dispatchers.IO) { it.code to it.body.string() } }
    }
}

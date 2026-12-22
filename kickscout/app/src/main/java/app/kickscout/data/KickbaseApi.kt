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

/** Read-only client: nothing in here can place a bid, sell a player or change a line-up. */
class KickbaseApi(
    private val store: SessionStore,
    private val baseUrl: HttpUrl = "https://api.kickbase.com/".toHttpUrl(),
    private val language: String = "en",
) {
    val json = Json { ignoreUnknownKeys = true; isLenient = true; coerceInputValues = true }

    private val http = OkHttpClient.Builder().callTimeout(30, TimeUnit.SECONDS).build()

    // One refresh is ~100 requests. Unlimited, they would land on an unofficial API as one burst.
    private val slots = Semaphore(8)
    private val refreshLock = Mutex()

    @Volatile var session: Session? = store.load()
        private set

    suspend fun login(email: String, password: String) {
        val body = LoginRequest(email.trim(), password, ext = true, loy = false, rep = emptyMap())
        val (code, text) = send(post("v4/user/login", json.encodeToString(LoginRequest.serializer(), body)))
        if (code >= 500 || code == 429) throw IOException("Kickbase answered HTTP $code")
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
    suspend fun matches(competition: String) =
        get("v4/competitions/$competition/matchdays", MatchdaysDto.serializer()).days.flatMap { it.matches }
    suspend fun team(competition: String, team: String, league: String) =
        get("v4/competitions/$competition/teams/$team/teamprofile?leagueId=$league", TeamDto.serializer())
    suspend fun player(league: String, player: String) =
        get("v4/leagues/$league/players/$player", PlayerDto.serializer())
    suspend fun performance(competition: String, player: String) =
        get("v4/competitions/$competition/players/$player/performance", PerformanceDto.serializer())
    suspend fun valueHistory(competition: String, player: String) =
        get("v4/competitions/$competition/players/$player/marketvalue/92", ValueHistoryDto.serializer()).points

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
                else -> throw IOException("Kickbase answered HTTP $code for ${path.substringBefore('?')}")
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
        if (code >= 500 || code == 429) throw IOException("Kickbase answered HTTP $code")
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

    private suspend fun send(request: Request): Pair<Int, String> = slots.withPermit {
        http.newCall(request).executeAsync().use { withContext(Dispatchers.IO) { it.code to it.body.string() } }
    }
}

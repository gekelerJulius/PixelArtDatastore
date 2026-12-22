package app.kickscout

import app.kickscout.data.KickbaseApi
import app.kickscout.data.Session
import app.kickscout.data.SessionStore
import mockwebserver3.Dispatcher
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import mockwebserver3.RecordedRequest
import java.time.Clock
import java.time.Instant
import java.time.ZoneOffset
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.random.Random

/** The captured payloads are from the evening before matchday 25 of 2025/26. */
val CAPTURED_AT: Clock = Clock.fixed(Instant.parse("2026-03-05T12:00:00Z"), ZoneOffset.UTC)

fun resource(name: String) = checkNotNull(FakeKickbase::class.java.getResource("/$name.json")).readText()

class MemoryStore(var session: Session? = null) : SessionStore {
    override fun load() = session
    override fun save(session: Session?) { this.session = session }
}

/**
 * Kickbase as far as this app sees it. Table and fixtures are real captures (MIT,
 * github.com/kevinskyba/kickbase-api-doc); the players are invented, in the captured shapes.
 */
class FakeKickbase : Dispatcher() {
    val server = MockWebServer().also { it.dispatcher = this }
    val requests = ConcurrentLinkedQueue<String>()
    @Volatile var validToken = "t1"
    @Volatile var refreshable = true
    @Volatile var broken: Regex? = null
    /** As Kickbase treats accounts without membership: no 7-day trend and no line-up forecast. */
    @Volatile var member = true

    class P(val id: Int, val name: String, val team: String, val pos: Int, val value: Long, val avg: Int, val starts: Double, val status: Int, val week: Long)

    val players: List<P> = run {
        val random = Random(7)
        val names = "Adler Brandt Cramer Decker Ebner Falk Gruber Hahn Imhof Jansen Kessler Lorenz Maurer Nowak Ott Pohl Rauch Sander Thoma Ulbrich Voss Wendt Ziegler".split(" ")
        val teams = Regex("\"tid\":\"(\\d+)\"").findAll(resource("table")).map { it.groupValues[1] }.toList()
        teams.flatMap { team ->
            (0 until 24).map { i ->
                val starts = if (i < 11) random.nextDouble(0.65, 1.0) else random.nextDouble(0.0, 0.5)
                val quality = random.nextDouble(20.0, 150.0) * (0.5 + starts / 2)
                val value = (quality * quality * 1500 * random.nextDouble(0.5, 1.6)).toLong().coerceAtLeast(500_000)
                val status = when (random.nextInt(20)) { 0 -> 1; 1 -> 2; 2 -> 32; else -> 0 }
                P(
                    1000 + team.toInt() * 100 + i, names[random.nextInt(names.size)], team,
                    when (i % 11) { 0 -> 1; in 1..4 -> 2; in 5..8 -> 3; else -> 4 },
                    value, quality.toInt(), starts, status, (value * random.nextDouble(-0.1, 0.12)).toLong(),
                )
            }
        }
    }
    val squad = players.shuffled(Random(1)).let { all ->
        mapOf(1 to 1, 2 to 5, 3 to 5, 4 to 3).flatMap { (pos, n) -> all.filter { it.pos == pos }.take(n) }
    }
    val market = players.filter { it !in squad && it.starts > 0.2 }.shuffled(Random(2)).take(14)

    fun api(store: SessionStore) = KickbaseApi(store, server.url("/"))

    override fun dispatch(request: RecordedRequest): MockResponse {
        val path = request.url.encodedPath
        requests += path
        if (broken?.containsMatchIn(path) == true) return MockResponse(code = 400)
        val body = request.body?.utf8().orEmpty()
        if (path == "/v4/user/login") {
            return if ("\"pass\":\"right\"" in body) ok(session("t1")) else MockResponse(code = 401, body = """{"err":5,"errMsg":"AccessDenied"}""")
        }
        if (path == "/v4/user/refreshtokens") {
            if (!refreshable || "\"rtkn\":\"r1\"" !in body) return MockResponse(code = 401)
            validToken = "t2"
            return ok(session("t2"))
        }
        if (request.headers["Authorization"] != "Bearer $validToken") return MockResponse(code = 403)
        val id = Regex("/(?:players|teams)/(\\d+)").find(path)?.groupValues?.get(1)
        val player = players.find { "${it.id}" == id }
        return when {
            path == "/v4/leagues/selection" -> ok("""{"it":[{"i":"9","n":"Rush","cpi":"1","gpm":3},{"i":"77","n":"Sunday League","cpi":"1","gpm":1}],"anol":2}""")
            path.endsWith("/me/budget") -> ok("""{"pbaa":8100000.0,"b":12600000.0,"bs":1}""")
            path.endsWith("/table") -> ok(resource("table"))
            path.endsWith("/matchdays") -> ok(resource("matchdays"))
            path.endsWith("/teamprofile") -> ok(
                """{"tid":"$id","tn":"x","tv":${players.filter { it.team == id }.sumOf { it.value }},"it":[${players.filter { it.team == id }.joinToString { common(it) }}]}""",
            )
            path.endsWith("/market") -> ok("""{"it":[${market.withIndex().joinToString { (i, p) ->
                val seller = if (i == 0) ""","u":{"i":"55","n":"Toni"}""" else ""
                common(p, ""","fn":"Max","prc":${if (i == 0) p.value * 3 / 2 else p.value},"exs":${3600 * (i + 2)}$seller""")
            }}]}""")
            path.endsWith("/squad") -> ok("""{"it":[${squad.joinToString { common(it, ""","mvgl":${it.week * 3},"tfhmvt":${it.week / 7}""") }}]}""")
            path.endsWith("/performance") -> ok(performance(player!!))
            "/marketvalue/" in path -> ok("""{"it":[${(0..10).joinToString { """{"dt":${20400 + it},"mv":${player!!.value - (10 - it) * 1000}}""" }}]}""")
            player != null -> ok("""{"i":"$id","fn":"Max","ln":"${player.name}","st":${player.status},"tfhmvt":${player.week / 6}${if (player.status == 1) ""","stxt":"Muscle problems - misses the next match"""" else ""}}""")
            else -> MockResponse(code = 404)
        }
    }

    private fun session(token: String) = """{"u":{"id":"42","name":"me"},"tkn":"$token","rtkn":"r1"}"""

    private fun common(p: P, extra: String = ""): String {
        val probability = when { p.status == 1 -> 5; p.starts > 0.85 -> 1; p.starts > 0.6 -> 2; p.starts > 0.3 -> 3; else -> 4 }
        val paid = if (member) ""","sdmvt":${p.week},"prob":$probability""" else ""
        return """{"i":"${p.id}","n":"${p.name}","tid":"${p.team}","pos":${p.pos},"st":${p.status},"mv":${p.value},"ap":${p.avg},"p":${p.avg * 20}$paid$extra}"""
    }

    private fun performance(p: P): String {
        val random = Random(p.id)
        val matches = (1..34).joinToString { day ->
            val date = Instant.parse("2025-08-23T13:30:00Z").plusSeconds(day * 7L * 86400).toString()
            if (day > 24) return@joinToString """{"day":$day,"md":"$date","st":0,"mdst":0}"""
            val (role, minutes) = if (random.nextDouble() < p.starts) 5 to 90 else if (random.nextBoolean()) 3 to 20 else 4 to 0
            """{"day":$day,"p":${if (minutes > 0) p.avg + random.nextInt(-30, 31) else 0},"mp":"$minutes'","md":"$date","st":$role,"mdst":2}"""
        }
        return """{"it":[{"ti":"2025/2026","n":"Bundesliga","ph":[$matches]}]}"""
    }

    private fun ok(body: String) = MockResponse(code = 200, body = body)
}

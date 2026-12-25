package app.kickscout

import app.kickscout.data.HistoryReader
import app.kickscout.data.KickbaseApi
import app.kickscout.data.Session
import app.kickscout.data.SessionStore
import app.kickscout.data.TextStore
import java.time.Clock
import java.time.Instant
import java.time.ZoneOffset
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.random.Random
import mockwebserver3.Dispatcher
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import mockwebserver3.RecordedRequest

/** The captured payloads are from the evening before matchday 25 of 2025/26. */
val CAPTURED_AT: Clock = Clock.fixed(Instant.parse("2026-03-05T12:00:00Z"), ZoneOffset.UTC)

private val TODAY = CAPTURED_AT.instant().epochSecond / 86400

fun resource(name: String) = checkNotNull(FakeKickbase::class.java.getResource("/$name.json")).readText()

class MemoryStore(var session: Session? = null) : SessionStore {
    override fun load() = session
    override fun save(session: Session?) { this.session = session }
}

class MemoryFiles : TextStore {
    val files = mutableMapOf<String, String>()
    override fun read(name: String) = files[name]
    override fun write(name: String, text: String) { files[name] = text }
    override fun delete(name: String) { files -= name }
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
    /** Milliseconds the market takes, to look at the app while it waits. */
    @Volatile var delay = 0L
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

    /** Every call that would change the account, as "METHOD path body". */
    val writes = ConcurrentLinkedQueue<String>()
    val bids = java.util.concurrent.ConcurrentHashMap<Int, Long>()
    val sold = java.util.Collections.synchronizedSet(mutableSetOf<Int>())
    val listed = java.util.Collections.synchronizedSet(mutableSetOf(squad[3].id))
    /** The line-up as set: the user forgot to replace anybody and leaves one place empty. */
    @Volatile var lineup: List<String> = squad.filter { it.pos < 4 }.map { "${it.id}" }.take(10)
    /** What the next write gets instead of a success. */
    @Volatile var nextWrite: MockResponse? = null

    class Deal(val manager: Int, val player: P, val type: Int, val price: Long, val date: Instant)
    /** A year's rise of a quarter with waves on it, today at the top of a rise for one half and of a fall for the other. */
    private fun valueOn(p: P, day: Long) =
        (p.value * (800 + 200 * (day - TODAY + 364) / 364) / 1000 * (1 + (if (p.id % 2 == 0) 0.04 else -0.04) * kotlin.math.sin((day - TODAY) / 4.0))).toLong()
    /** Matchday 25 under way: one match over, one running. */
    @Volatile var live = false
    /** Two auctions every five days for ten months, won by managers 1 to 5; 42 is the user. */
    val deals: List<Deal> = run {
        val random = Random(11)
        (0 until 120).map { i ->
            val date = CAPTURED_AT.instant().minusSeconds((i * 60L + 5) * 3600)
            val player = players[random.nextInt(players.size)]
            val manager = if (i % 8 == 0) 42 else 1 + random.nextInt(5)
            val premium = 1 + 0.02 + 0.12 * random.nextDouble() * random.nextDouble() * 2
            Deal(manager, player, 1, (valueOn(player, date.epochSecond / 86400) * premium).toLong(), date)
        }.flatMap { bought ->
            // The user sells every purchase a day later, in turn 10% above and 10% below what he paid.
            if (bought.manager != 42) listOf(bought) else listOf(
                Deal(42, bought.player, 2, bought.price * (if (bought.player.id % 2 == 0) 11 else 9) / 10, bought.date.plusSeconds(86400)), bought,
            )
        }.sortedByDescending { it.date }
    }

    fun reader(api: KickbaseApi, files: TextStore = MemoryFiles()) = HistoryReader(api, files, CAPTURED_AT)
    fun api(store: SessionStore) = KickbaseApi(store, server.url("/"))

    override fun dispatch(request: RecordedRequest): MockResponse {
        val path = request.url.encodedPath
        requests += path
        if (delay > 0 && "/market" in path) Thread.sleep(delay)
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
        if (request.method != "GET") return write(request.method, path, body)
        val id = Regex("/(?:players|teams)/(\\d+)").find(path)?.groupValues?.get(1)
        val player = players.find { "${it.id}" == id }
        return when {
            path == "/v4/leagues/selection" -> ok("""{"it":[{"i":"9","n":"Rush","cpi":"1","gpm":3},{"i":"77","n":"Sunday League","cpi":"1","gpm":1}],"anol":2}""")
            path.endsWith("/me/budget") -> ok("""{"pbaa":8100000.0,"b":12600000.0,"bs":1}""")
            path.endsWith("/table") -> ok(resource("table"))
            path.endsWith("/matchdays") -> ok(if (!live) resource("matchdays") else resource("matchdays").replace("\"day\":17}", "\"day\":25}").liveMatch("8534", 2, 3, 1, "90").liveMatch("8527", 1, 0, 1, "67"))
            path.endsWith("/teamcenter") -> {
                val manager = path.split("/")[5].toInt()
                if (request.url.queryParameter("dayNumber") != "25") return MockResponse(code = 400)
                val his = if (manager == 42) squad.take(11) else players.filter { it !in squad && it !in market && it.id % 6 == manager }.take(11)
                val rows = his.withIndex().joinToString { (i, p) ->
                    val state = if (!live) 0 else when (i % 3) { 0 -> 2; 1 -> 1; else -> 0 }
                    """{"i":"${p.id}","n":"${p.name}","tid":"${p.team}","mst":$state,"ictp":${i == 0 && manager == 42}${if (state > 0) ""","p":${p.avg}""" else ""}}"""
                }
                ok("""{"us":[{"i":"$manager","mdp":${if (manager == 4) 0 else 5},"pa":${manager != 4}}],"lp":[$rows],"nlp":[]}""")
            }
            path.endsWith("/teamprofile") -> ok(
                """{"tid":"$id","tn":"x","tv":${players.filter { it.team == id }.sumOf { it.value }},"it":[${players.filter { it.team == id }.joinToString { common(it) }}]}""",
            )
            path.endsWith("/overview") -> ok(
                """{"dt":"2025-07-01T00:00:00Z","b":50000000,"us":[{"i":"42","n":"me"},${(1..5).joinToString { """{"i":"$it","n":"Rival $it "}""" }}]}""",
            )
            path.endsWith("/ranking") -> ok("""{"us":[${(listOf(42) + (1..5)).joinToString { """{"i":"$it","n":"${if (it == 42) "me" else "Rival $it "}","mdp":5,"sp":${9000 + it * 37},"tv":${120_000_000 + it * 1_000_000}}""" }}]}""")
            path.contains("/managers/") && path.endsWith("/squad") -> {
                val manager = path.split("/")[5].toInt()
                val his = if (manager == 42) squad else players.filter { it !in squad && it !in market && it.id % 6 == manager }.take(14)
                ok("""{"u":"$manager","it":[${his.joinToString { """{"pi":"${it.id}","pn":"${it.name}"}""" }}]}""")
            }
            path.endsWith("/transfer") -> {
                val manager = path.split("/")[5].toInt()
                val start = request.url.queryParameter("start")!!.toInt()
                val mine = deals.filter { it.manager == manager }.drop(start).take(25)
                ok("""{"it":[${mine.joinToString { """{"pi":"${it.player.id}","pn":"x","tty":${it.type},"trp":${it.price},"dt":"${it.date}"}""" }}]}""")
            }
            path.endsWith("/scoutedplayers") -> ok("""{"it":[{"pi":"${market[2].id}"}]}""")
            path.endsWith("/transferHistory") -> ok("""{"it":[{"u":"1","unm":"Rival 1","dt":"2025-11-09T22:27:39Z","trp":5100000,"t":1},{"dt":"2025-11-14T05:36:32Z","trp":5000000,"t":2}]}""")
            path.endsWith("/market") -> ok("""{"it":[${squad.filter { it.id in listed && it.id !in sold }.joinToString("") { common(it, ""","u":{"i":"42","n":"me"},"ofs":[{"uoid":"o9","u":"3","unm":"Rival 3","uop":${it.value + 250_000}}]""") + "," }}${market.withIndex().joinToString { (i, p) ->
                val seller = (if (i == 0) ""","u":{"i":"55","n":"Toni"}""" else "") +
                    bids[p.id]?.let { ""","uoid":"b${p.id}","uop":$it""" }.orEmpty()
                common(p, ""","fn":"Max","prc":${if (i == 0) p.value * 3 / 2 else p.value},"exs":${3600 * (i + 2)}$seller""")
            }}]}""")
            path.endsWith("/squad") -> ok("""{"it":[${squad.filter { it.id !in sold }.joinToString { common(it, ""","mvgl":${it.week * 3},"tfhmvt":${it.week / 7}${lineup.indexOf("${it.id}").let { slot -> if (slot < 0) "" else ""","lo":$slot""" }}""") }}]}""")
            path.endsWith("/performance") -> ok(performance(player!!))
            path.endsWith("/marketvalue/365") -> ok("""{"it":[${(TODAY - 364..TODAY).joinToString { """{"dt":$it,"mv":${valueOn(player!!, it)}}""" }}]}""")
            member && "/marketvalue/" in path -> ok("""{"it":[${(TODAY - 91..TODAY).joinToString { """{"dt":$it,"mv":${valueOn(player!!, it)}}""" }}]}""")
            "/marketvalue/" in path -> ok("""{"it":[${(0..10).joinToString { """{"dt":${20400 + it},"mv":${player!!.value - (10 - it) * 1000}}""" }}]}""")
            player != null -> ok("""{"i":"$id","fn":"Max","ln":"${player.name}","shn":7,"tn":"Gladbach","tp":${player.avg * 20},"ap":${player.avg},"g":6,"a":3,"cs":4,"y":2,"sec":${1500 * 60},"smc":17,"ismc":22,"st":${player.status},"tfhmvt":${player.week / 6}${if (player.status == 1) ""","stxt":"Muscle problems - misses the next match"""" else ""}}""")
            else -> MockResponse(code = 404)
        }
    }

    private fun write(method: String, path: String, body: String): MockResponse {
        writes += "$method $path $body".trim()
        nextWrite?.let { nextWrite = null; return it }
        val id = Regex("/market/(\\d+)").find(path)?.groupValues?.get(1)?.toInt()
        when {
            method == "POST" && path.endsWith("/offers") -> bids[id!!] = Regex("\\d+").find(body)!!.value.toLong()
            method == "DELETE" && "/offers/" in path -> bids.remove(id!!)
            method == "POST" && (path.endsWith("/sell") || path.endsWith("/accept")) -> sold += id!!
            method == "POST" && path.endsWith("/market") -> listed += Regex("\"pi\":\"(\\d+)\"").find(body)!!.groupValues[1].toInt()
            method == "DELETE" && id != null -> listed -= id
            path.endsWith("/lineup") -> lineup = Regex("\"(\\d+)\"").findAll(body).map { it.groupValues[1] }.toList()
        }
        return MockResponse(code = 204)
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
            """{"day":$day,"p":${if (minutes > 0) p.avg + random.nextInt(-30, 31) else 0},"mp":"$minutes'","md":"$date","st":$role,"mdst":2,"t1":"${if (day % 2 == 0) p.team else "2"}","t2":"${if (day % 2 == 0) "3" else p.team}","t1g":${day % 4},"t2g":${day % 3}}"""
        }
        return """{"it":[{"ti":"2025/2026","n":"Bundesliga","ph":[$matches]}]}"""
    }

    private fun String.liveMatch(id: String, state: Int, home: Int, away: Int, minute: String) =
        replace(Regex("(\"mi\":\\s*\"$id\"[^}]*?\"st\":\\s*)0"), "$1$state,\"t1g\":$home,\"t2g\":$away,\"mtd\":\"$minute\"")

    private fun ok(body: String) = MockResponse(code = 200, body = body)
}

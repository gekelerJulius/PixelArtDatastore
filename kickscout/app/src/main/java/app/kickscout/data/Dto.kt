package app.kickscout.data

import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder

/*
 * Kickbase has no public API documentation. The keys below were cross-checked against the mappers in
 * Kickbase's own web client (play.kickbase.com), github.com/kevinskyba/kickbase-api-doc and
 * github.com/casudo/Kickbase-Insights. Every field has a default, so a key Kickbase stops sending
 * costs one factor of the score and not the whole refresh.
 */

/** Amounts arrive as `500000` on one endpoint and `30000000.0` on another. */
object LooseLong : KSerializer<Long> {
    override val descriptor = PrimitiveSerialDescriptor("LooseLong", PrimitiveKind.LONG)
    override fun serialize(encoder: Encoder, value: Long) = encoder.encodeLong(value)
    override fun deserialize(decoder: Decoder): Long = decoder.decodeDouble().toLong()
}
typealias Amount = @Serializable(with = LooseLong::class) Long

@Serializable
data class LoginRequest(
    @SerialName("em") val email: String,
    @SerialName("pass") val password: String,
    val ext: Boolean,
    val loy: Boolean,
    val rep: Map<String, String>,
)

@Serializable data class RefreshRequest(@SerialName("rtkn") val refreshToken: String)

/** Also the answer of `refreshtokens`. A refusal can be HTTP 200 carrying [error]. */
@Serializable
data class LoginResponse(
    @SerialName("u") val user: UserDto? = null,
    @SerialName("tkn") val token: String = "",
    @SerialName("rtkn") val refreshToken: String? = null,
    @SerialName("err") val error: Int? = null,
    @SerialName("errMsg") val errorMessage: String? = null,
)
@Serializable data class UserDto(val id: String = "", val name: String = "")

@Serializable data class LeaguesDto(@SerialName("it") val items: List<LeagueDto> = emptyList())
@Serializable
data class LeagueDto(
    @SerialName("i") val id: String = "",
    @SerialName("n") val name: String = "",
    @SerialName("cpi") val competitionId: String = "1",
    /** 1 and 2 are the classic modes; 3 Rush and 4 Arena have no transfer market. */
    @SerialName("gpm") val gameMode: Int = 1,
)

@Serializable
data class BudgetDto(
    @SerialName("b") val budget: Amount = 0,
    /** What is left if every open bid of the user is accepted. */
    @SerialName("pbaa") val afterBids: Amount? = null,
)

@Serializable data class MarketDto(@SerialName("it") val items: List<MarketPlayerDto> = emptyList())
@Serializable
data class MarketPlayerDto(
    @SerialName("i") val id: String = "",
    @SerialName("fn") val firstName: String = "",
    @SerialName("n") val lastName: String = "",
    @SerialName("tid") val teamId: String = "",
    @SerialName("pos") val position: Int = 0,
    @SerialName("st") val status: Int = 0,
    @SerialName("mv") val marketValue: Amount = 0,
    @SerialName("p") val totalPoints: Int? = null,
    @SerialName("ap") val averagePoints: Int? = null,
    @SerialName("prc") val price: Amount? = null,
    @SerialName("exs") val expiresInSeconds: Amount? = null,
    @SerialName("ofc") val offerCount: Int = 0,
    @SerialName("u") val seller: SellerDto? = null,
    @SerialName("uop") val myOffer: Amount? = null,
    @SerialName("uoid") val myOfferId: String? = null,
    @SerialName("prob") val probability: Int? = null,
)
@Serializable data class SellerDto(@SerialName("i") val id: String = "", @SerialName("n") val name: String = "")

@Serializable data class SquadDto(@SerialName("it") val items: List<SquadPlayerDto> = emptyList())
@Serializable
data class SquadPlayerDto(
    @SerialName("i") val id: String = "",
    @SerialName("n") val lastName: String = "",
    @SerialName("tid") val teamId: String = "",
    @SerialName("pos") val position: Int = 0,
    @SerialName("st") val status: Int = 0,
    @SerialName("mv") val marketValue: Amount = 0,
    @SerialName("p") val totalPoints: Int? = null,
    @SerialName("ap") val averagePoints: Int? = null,
    @SerialName("sdmvt") val weekChange: Amount? = null,
    @SerialName("tfhmvt") val dayChange: Amount? = null,
    /** Market value minus what the user paid. */
    @SerialName("mvgl") val profit: Amount? = null,
    @SerialName("iotm") val onMarket: Boolean = false,
    @SerialName("prob") val probability: Int? = null,
)

@Serializable data class TableDto(@SerialName("it") val items: List<TableRowDto> = emptyList())
@Serializable
data class TableRowDto(
    @SerialName("tid") val teamId: String = "",
    @SerialName("tn") val name: String = "",
    @SerialName("cp") val points: Int = 0,
    @SerialName("cpl") val place: Int = 0,
    @SerialName("mc") val matches: Int = 0,
    @SerialName("gd") val goalDifference: Int = 0,
)

@Serializable data class MatchdaysDto(@SerialName("it") val days: List<MatchdayDto> = emptyList())
@Serializable data class MatchdayDto(val day: Int = 0, @SerialName("it") val matches: List<MatchDto> = emptyList())
@Serializable
data class MatchDto(
    val day: Int = 0,
    @SerialName("dt") val kickoff: String = "",
    @SerialName("t1") val home: String = "",
    @SerialName("t2") val away: String = "",
    @SerialName("t1sy") val homeSymbol: String = "",
    @SerialName("t2sy") val awaySymbol: String = "",
    /** 0 is not kicked off, 2 is finished. */
    @SerialName("st") val status: Int = 0,
)

@Serializable
data class TeamDto(
    @SerialName("tid") val id: String = "",
    @SerialName("tn") val name: String = "",
    @SerialName("tv") val squadValue: Amount = 0,
    @SerialName("it") val players: List<TeamPlayerDto> = emptyList(),
)
@Serializable
data class TeamPlayerDto(
    @SerialName("i") val id: String = "",
    @SerialName("n") val lastName: String = "",
    @SerialName("tid") val teamId: String = "",
    @SerialName("pos") val position: Int = 0,
    @SerialName("st") val status: Int = 0,
    @SerialName("mv") val marketValue: Amount = 0,
    @SerialName("p") val totalPoints: Int? = null,
    @SerialName("ap") val averagePoints: Int? = null,
    @SerialName("sdmvt") val weekChange: Amount? = null,
    /** 1 certain, 2 expected, 3 uncertain, 4 unlikely, 5 out. */
    @SerialName("prob") val probability: Int? = null,
)

@Serializable
data class PlayerDto(
    @SerialName("i") val id: String = "",
    @SerialName("fn") val firstName: String = "",
    @SerialName("stxt") val statusText: String? = null,
    @SerialName("tfhmvt") val dayChange: Amount? = null,
    @SerialName("g") val goals: Int = 0,
    @SerialName("a") val assists: Int = 0,
    @SerialName("prob") val probability: Int? = null,
)

@Serializable data class PerformanceDto(@SerialName("it") val seasons: List<SeasonDto> = emptyList())
@Serializable data class SeasonDto(@SerialName("ph") val matches: List<PerformanceMatchDto> = emptyList())
@Serializable
data class PerformanceMatchDto(
    val day: Int = 0,
    @SerialName("p") val points: Int = 0,
    /** For example `97'`. */
    @SerialName("mp") val minutes: String? = null,
    @SerialName("md") val kickoff: String = "",
    /** 5 started, 3 came on, 4 stayed on the bench, anything else was not in the squad. */
    @SerialName("st") val role: Int = 0,
    @SerialName("mdst") val matchStatus: Int = 0,
)

@Serializable data class ValueHistoryDto(@SerialName("it") val points: List<ValuePointDto> = emptyList())
@Serializable data class ValuePointDto(@SerialName("dt") val day: Int = 0, @SerialName("mv") val value: Amount = 0)

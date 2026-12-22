package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import app.kickscout.data.Candidate
import app.kickscout.data.Listing
import app.kickscout.score.BidModel
import app.kickscout.score.RatedFixture
import app.kickscout.score.growth
import java.time.Clock
import java.time.Duration
import java.time.Instant
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

/** Replaced in tests, whose market was captured at a fixed moment. */
internal var clock: Clock = Clock.systemUTC()

internal val POSITIONS = mapOf(1 to "GK", 2 to "DEF", 3 to "MID", 4 to "FWD")

@Composable
internal fun Notice(text: String, color: Color = MaterialTheme.colorScheme.onSurfaceVariant) =
    Text(text, Modifier.padding(16.dp), color = color)

@Composable
internal fun ScoreBadge(candidate: Candidate, selling: Boolean) {
    val value = if (selling) candidate.card.sell else candidate.card.total
    // On the sell page a high number means "get rid of him", so the colour follows the player, not the number.
    // Totals bunch around 50, so the colour is spread wider than the number.
    val colour = scale((50 + (candidate.card.total - 50) * 1.7).roundToInt().coerceIn(0, 100))
    Box(
        Modifier.size(52.dp).background(colour.copy(alpha = 0.42f), RoundedCornerShape(14.dp)).semantics {
            contentDescription = if (selling) "Sell score $value" else "Buy score $value"
        },
        Alignment.Center,
    ) {
        Text(
            if (candidate.card.estimated) "~$value" else "$value",
            style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
internal fun FixtureChip(rated: RatedFixture) {
    val fixture = rated.fixture
    // Upper case at home, lower case away: the convention of fantasy fixture tickers.
    val label = if (fixture.home) fixture.opponent.uppercase() else fixture.opponent.lowercase()
    Text(
        label, Modifier.background(scale(100 - rated.difficulty).copy(alpha = 0.28f), RoundedCornerShape(5.dp))
            .padding(horizontal = 6.dp, vertical = 2.dp)
            .semantics {
                contentDescription =
                    "${fixture.opponent} ${if (fixture.home) "home" else "away"}, difficulty ${rated.difficulty} of 100"
            },
        style = MaterialTheme.typography.labelMedium,
    )
}

/** Why he scores as he does and what is going on with him, in one line. */
internal fun note(candidate: Candidate, selling: Boolean): String? = listOfNotNull(
    candidate.card.availabilityReason,
    candidate.owned?.profit?.takeIf { selling }?.let { "${signedMoney(it)} since you bought him" },
    candidate.owned?.offers?.size?.takeIf { it > 0 }?.let { if (it == 1) "1 offer" else "$it offers" },
    "On the market".takeIf { selling && candidate.owned?.listed == true },
    "Needed for a legal line-up".takeIf { selling && candidate.owned?.needed == true },
    "In your squad".takeIf { !selling && candidate.owned != null },
    candidate.listing?.expiresAt?.let(::remaining),
    candidate.listing?.seller?.let { "from $it" },
    candidate.listing?.myOffer?.let { "you bid ${money(it)}" },
).joinToString(" · ").ifEmpty { null }

internal val Listing.ended get() = expiresAt != null && expiresAt <= clock.instant()

/** Only Kickbase's own listings go to the highest bid by themselves, so only those can be predicted. */
internal fun BidModel.priceFor(candidate: Candidate, chance: Double): Long? =
    if (candidate.listing == null || candidate.listing.seller != null || candidate.listing.ended) null
    else priceFor(chance, candidate.player.marketValue, growth(candidate.player.weekChange, candidate.player.marketValue))

internal fun money(value: Long): String = when {
    abs(value) >= 1_000_000 -> String.format(Locale.US, "€%.1fM", abs(value) / 1e6)
    abs(value) >= 1_000 -> "€${abs(value) / 1000}k"
    else -> "€${abs(value)}"
}.let { if (value < 0) "−$it" else it }

internal fun exactMoney(value: Long): String = String.format(Locale.US, "€%,d", value)
internal fun signedMoney(value: Long) = if (value > 0) "+${money(value)}" else money(value)

internal fun remaining(end: Instant): String {
    val left = Duration.between(clock.instant(), end)
    if (left.isNegative) return "ended, refresh to update"
    return "ends in " + if (left.toHours() > 0) "${left.toHours()}h ${left.toMinutes() % 60}m" else "${left.toMinutes() % 60}m"
}

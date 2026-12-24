package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.Listing
import app.kickscout.data.ended
import app.kickscout.data.priceFor
import app.kickscout.score.PlayerFacts
import coil3.compose.AsyncImage
import app.kickscout.score.BidModel
import app.kickscout.score.Forecast
import app.kickscout.score.ValueModel
import app.kickscout.score.RatedFixture
import java.time.Clock
import java.time.Duration
import java.time.Instant
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

/** Replaced in tests, whose market was captured at a fixed moment. */
internal var clock: Clock = Clock.systemUTC()

private const val IMAGES = "https://kickbase.b-cdn.net/"

/** His photo over his initials, which stay visible while it loads and when there is none. */
@Composable
internal fun Photo(player: PlayerFacts, size: Dp, image: String? = player.image, shape: Shape = CircleShape) {
    val initials = player.name.split(' ').filter { it.isNotEmpty() }.let { listOfNotNull(it.firstOrNull(), it.drop(1).lastOrNull()) }
    Box(Modifier.size(size).clip(shape).background(MaterialTheme.colorScheme.surfaceContainerHighest), Alignment.Center) {
        Text(
            initials.joinToString("") { it.take(1) }, Modifier.clearAndSetSemantics { },
            color = MaterialTheme.colorScheme.onSurfaceVariant, fontWeight = FontWeight.Medium,
        )
        if (image != null) AsyncImage(IMAGES + image, null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
    }
}

/** False where large text on a narrow phone needs the photo's room. */
@Composable
internal fun roomy() = LocalConfiguration.current.let { it.screenWidthDp / it.fontScale >= 330 }

/** Photo, name, price and score; everything else is an icon with a number. */
@Composable
internal fun PlayerRow(
    candidate: Candidate, selling: Boolean = false, model: BidModel? = null, owner: String? = null, forecast: Forecast? = null, onClick: () -> Unit,
) {
    val player = candidate.player
    val owned = candidate.owned
    val listing = candidate.listing
    val bid = remember(candidate, model) { model?.takeIf { !selling && listing?.ended == false }?.priceFor(candidate, 0.8) }
    Panel(Modifier.fillMaxWidth().padding(12.dp, 4.dp), onClick) {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
            if (roomy()) Face(candidate, 54.dp)
            Column(Modifier.weight(1f), Arrangement.spacedBy(5.dp)) {
                Text(player.name, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(money(candidate.price), style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                    player.weekChange?.takeIf { it != 0L }?.let { Trend(it) }
                    Fact(R.drawable.i_bar_chart, "${player.averagePoints}", "${player.averagePoints} points on average")
                    if (!roomy()) candidate.card.availabilityReason?.let { Fact(statusIcon(it), "", it, MaterialTheme.colorScheme.error) }
                    owned?.profit?.takeIf { selling }?.let { Fact(R.drawable.i_savings, signedMoney(it), "${signedMoney(it)} since you bought him") }
                    if (selling && owned?.needed == true) Fact(R.drawable.i_lock, "", "Needed for a legal line-up")
                    (listing?.seller ?: owner)?.let { Fact(R.drawable.i_person, it, "Belongs to $it") }
                    forecast?.let { Fact(R.drawable.i_insights, change(it.change), "Value ${change(it.change)} expected in ${ValueModel.HORIZON} evenings", scale(if (it.change > 0) 100 else 0)) }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) { candidate.card.fixtures.take(if (roomy()) 5 else 3).forEach { FixtureChip(it) } }
                if (listing?.myOffer != null) Fact(R.drawable.i_gavel, "${money(listing.myOffer)} bid", "You bid ${money(listing.myOffer)}", MaterialTheme.colorScheme.primary)
                else if (bid != null) Fact(R.drawable.i_gavel, "${money(bid)} · 80%", "A bid of ${money(bid)} has an 80% chance to win")
            }
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                ScoreBadge(candidate, selling)
                listing?.expiresAt?.let { TimeLeft(it) }
                val offers = owned?.offers?.size ?: 0
                if (offers > 0) Fact(R.drawable.i_mail, "$offers", "Offers: $offers", MaterialTheme.colorScheme.primary)
                else if (owned?.listed == true) Fact(R.drawable.i_storefront, "", "On the market")
                else if (owned != null && !selling) Fact(R.drawable.i_groups, "", "In your squad")
            }
        }
    }
}

/** His photo with his position on it, and a red mark when something keeps him from playing. */
@Composable
internal fun Face(candidate: Candidate, size: Dp, image: String? = candidate.player.image) = Box(contentAlignment = Alignment.BottomCenter) {
    Box(Modifier.padding(bottom = 7.dp)) {
        Photo(candidate.player, size, image)
        candidate.card.availabilityReason?.let {
            Box(Modifier.align(Alignment.TopEnd).size(22.dp).background(MaterialTheme.colorScheme.errorContainer, CircleShape), Alignment.Center) {
                Sym(statusIcon(it), it, 14.dp, MaterialTheme.colorScheme.onErrorContainer)
            }
        }
    }
    Text(
        POSITIONS[candidate.player.position] ?: "?",
        Modifier.background(positionColour(candidate.player.position), RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 1.dp),
        color = Color.White, style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold,
    )
}

private fun positionColour(position: Int) = when (position) { 1 -> Color(0xFF9A5B00); 2 -> Color(0xFF2563A8); 3 -> Color(0xFF5B4BB5); else -> Color(0xFFB03A48) }

private fun statusIcon(reason: String) = when (reason) {
    "Injured", "Knock", "Rehab training" -> R.drawable.i_medical_services
    "Rarely plays" -> R.drawable.i_event_seat
    else -> R.drawable.i_block
}

@Composable
internal fun Trend(change: Long) = Fact(
    if (change > 0) R.drawable.i_trending_up else R.drawable.i_trending_down, money(kotlin.math.abs(change)), "${signedMoney(change)} in 7 days", scale(if (change > 0) 100 else 0),
)

@Composable
internal fun TimeLeft(end: Instant) {
    val left = Duration.between(clock.instant(), end)
    val urgent = left < Duration.ofHours(2)
    Fact(
        R.drawable.i_timer, if (left.isNegative) "over" else if (left.toHours() >= 24) "${left.toDays()}d" else if (left.toHours() > 0) "${left.toHours()}h" else "${left.toMinutes()}m",
        remaining(end), if (urgent) MaterialTheme.colorScheme.error else quiet, MaterialTheme.typography.labelLarge,
    )
}

internal val POSITIONS = mapOf(1 to "GK", 2 to "DEF", 3 to "MID", 4 to "FWD")

@Composable
internal fun ScoreBadge(candidate: Candidate, selling: Boolean) {
    val value = if (selling) candidate.card.sell else candidate.card.total
    // On the sell page a high number means "get rid of him", so the colour follows the player, not the number.
    // Totals bunch around 50, so the colour is spread wider than the number.
    val colour = scale((50 + (candidate.card.total - 50) * 1.7).roundToInt().coerceIn(0, 100))
    Box(
        Modifier.size(54.dp).background(colour.copy(alpha = 0.45f), RoundedCornerShape(16.dp)).semantics {
            contentDescription = if (selling) "Sell score $value" else "Buy score $value"
        },
        Alignment.Center,
    ) {
        Text(
            if (candidate.card.estimated) "~$value" else "$value",
            style = if (candidate.card.estimated) MaterialTheme.typography.titleMedium else MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, maxLines = 1,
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

internal val Listing.ended get() = ended(clock.instant())

internal fun money(value: Long): String = when {
    abs(value) >= 1_000_000 -> String.format(Locale.US, "€%.1fM", abs(value) / 1e6)
    abs(value) >= 1_000 -> "€${abs(value) / 1000}k"
    else -> "€${abs(value)}"
}.let { if (value < 0) "−$it" else it }

internal fun exactMoney(value: Long): String = String.format(Locale.US, "€%,d", value)
internal fun signedMoney(value: Long) = if (value > 0) "+${money(value)}" else money(value)

internal fun remaining(end: Instant): String {
    val left = Duration.between(clock.instant(), end)
    if (left.isNegative) return "Ended, refresh to update"
    return "Ends in ${span(left)}"
}

internal fun span(time: Duration) = when {
    time.toDays() > 0 -> "${time.toDays()}d ${time.toHours() % 24}h"
    time.toHours() > 0 -> "${time.toHours()}h ${time.toMinutes() % 60}m"
    else -> "${time.toMinutes()}m"
}

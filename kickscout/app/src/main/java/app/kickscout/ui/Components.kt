package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.Listing
import app.kickscout.data.ended
import app.kickscout.data.gain
import app.kickscout.score.PlayerFacts
import coil3.compose.AsyncImage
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

/** Who, how much, how good. [detail] takes the place of the trend where the list is sorted by something else. */
@Composable
internal fun PlayerRow(
    candidate: Candidate, i: Int, n: Int, selling: Boolean = false, owner: String? = null, detail: (@Composable () -> Unit)? = null, onClick: () -> Unit,
) {
    val player = candidate.player
    val owned = candidate.owned
    val listing = candidate.listing
    Slice(i, n, onClick, if (roomy()) 72.dp else 16.dp) {
        if (roomy()) Face(candidate, 44.dp)
        Column(Modifier.weight(1f), Arrangement.spacedBy(3.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(player.name, Modifier.weight(1f, fill = false), style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                val offers = owned?.offers?.size ?: 0
                if (offers > 0) Fact(R.drawable.i_mail, "$offers", "Offers: $offers", MaterialTheme.colorScheme.primary)
                else if (owned?.listed == true) Fact(R.drawable.i_storefront, "", "On the market")
                else if (owned != null && !selling) Fact(R.drawable.i_groups, "", "In your squad")
                if (selling && owned?.needed == true) Fact(R.drawable.i_lock, "", "Needed for a legal line-up")
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(2.dp), itemVerticalAlignment = Alignment.CenterVertically) {
                Text(POSITIONS[player.position] ?: "?", color = quiet)
                Text(money(candidate.price), fontWeight = FontWeight.Medium)
                if (detail != null) detail() else player.weekChange?.takeIf { it != 0L }?.let { Trend(it) }
                if (!roomy()) candidate.card.availabilityReason?.let { Fact(statusIcon(it), "", it, MaterialTheme.colorScheme.error) }
            }
            // At most one line more, and only for what the user has done or has to know.
            if (listing?.myOffer != null) Fact(R.drawable.i_gavel, "Your bid ${money(listing.myOffer)}", "You bid ${money(listing.myOffer)}", MaterialTheme.colorScheme.primary)
            else (listing?.seller ?: owner)?.let { Fact(R.drawable.i_person, it, "Belongs to $it") }
        }
        listing?.expiresAt?.let { TimeLeft(it) }
        ScoreRing(candidate, selling)
    }
}

/** The players as one group. */
internal fun LazyListScope.players(
    candidates: List<Candidate>, key: String = "", selling: Boolean = false, owner: (String) -> String? = { null },
    detail: (@Composable (Candidate) -> Unit)? = null, onOpen: (String) -> Unit,
) = itemsIndexed(candidates, key = { _, it -> key + it.player.id }) { i, candidate ->
    PlayerRow(candidate, i, candidates.size, selling, owner(candidate.player.id), detail?.let { { it(candidate) } }) { onOpen(candidate.player.id) }
}

/** His photo, with a red mark when something keeps him from playing. */
@Composable
internal fun Face(candidate: Candidate, size: Dp, image: String? = candidate.player.image) = Box {
    Photo(candidate.player, size, image)
    candidate.card.availabilityReason?.let {
        Box(
            Modifier.align(Alignment.BottomEnd).offset(3.dp, 2.dp).size(size / 5 + 11.dp).background(MaterialTheme.colorScheme.surfaceContainer, CircleShape).padding(2.dp)
                .background(MaterialTheme.colorScheme.errorContainer, CircleShape),
            Alignment.Center,
        ) { Sym(statusIcon(it), it, size / 10 + 7.dp, MaterialTheme.colorScheme.onErrorContainer) }
    }
}

private fun statusIcon(reason: String) = when (reason) {
    "Injured", "Knock", "Rehab training" -> R.drawable.i_medical_services
    "Rarely plays" -> R.drawable.i_event_seat
    else -> R.drawable.i_block
}

@Composable
internal fun Trend(change: Long) = Fact(
    if (change > 0) R.drawable.i_trending_up else R.drawable.i_trending_down, money(abs(change)), "${signedMoney(change)} in 7 days", gain(change > 0),
)

@Composable
internal fun TimeLeft(end: Instant) {
    val left = Duration.between(clock.instant(), end)
    Text(
        if (left.isNegative) "over" else if (left.toHours() >= 24) "${left.toDays()}d" else if (left.toHours() > 0) "${left.toHours()}h" else "${left.toMinutes()}m",
        Modifier.clearAndSetSemantics { contentDescription = remaining(end) },
        color = if (left < Duration.ofHours(2)) MaterialTheme.colorScheme.error else quiet, style = MaterialTheme.typography.labelLarge,
    )
}

internal val POSITIONS = mapOf(1 to "GK", 2 to "DEF", 3 to "MID", 4 to "FWD")

@Composable
internal fun ScoreRing(candidate: Candidate, selling: Boolean = false, size: Dp = 46.dp) {
    val card = candidate.card
    val value = if (selling) card.sell else card.total
    // On the sell page a high number means "get rid of him", so the colour follows the player, not the number.
    // Totals bunch around 50, so the colour is spread wider than the number.
    val colour = scale((50 + (card.total - 50) * 1.7).roundToInt().coerceIn(0, 100))
    Ring(
        value, if (card.estimated) colour.copy(alpha = 0.55f) else colour,
        (if (selling) "Sell score $value" else "Buy score $value") + if (card.estimated) ", estimated" else "", size,
        ink = if (card.estimated) quiet else MaterialTheme.colorScheme.onSurface,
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

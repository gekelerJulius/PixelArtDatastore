package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.material3.TextButton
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
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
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

@Composable
internal fun PlayerRow(
    candidate: Candidate, selling: Boolean = false, model: BidModel? = null, owner: String? = null, forecast: Forecast? = null, onClick: () -> Unit,
) {
    val player = candidate.player
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Row(
        Modifier.fillMaxWidth().clickable(onClick = onClick).padding(horizontal = 16.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically,
    ) {
        if (roomy()) Photo(player, 46.dp)
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    player.name, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium,
                    maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
                Text(money(candidate.price), style = MaterialTheme.typography.titleMedium)
            }
            // Flows onto a second line with large text instead of squeezing the first column.
            FlowRow(Modifier.fillMaxWidth(), Arrangement.SpaceBetween) {
                Text(
                    "${POSITIONS[player.position] ?: "?"} · ${player.team} · ${player.averagePoints} pts",
                    color = quiet, style = MaterialTheme.typography.bodyMedium,
                )
                player.weekChange?.takeIf { it != 0L }?.let { change ->
                    Text(
                        "${signedMoney(change)} / 7d", color = scale(if (change > 0) 100 else 0),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                candidate.card.fixtures.forEach { FixtureChip(it) }
            }
            forecast?.let { Text("Value ${change(it.change)} expected in ${ValueModel.HORIZON} evenings", style = MaterialTheme.typography.bodySmall) }
            candidate.listing?.expiresAt?.let { TimeLeft(it) }
            note(candidate, selling, owner)?.let { Text(it, color = quiet, style = MaterialTheme.typography.bodySmall) }
            if (!selling) remember(candidate, model) { model?.takeIf { candidate.listing?.ended == false }?.priceFor(candidate, 0.8) }?.let {
                Text("Bid about ${money(it)} for an 80% chance", style = MaterialTheme.typography.bodySmall)
            }
        }
        ScoreBadge(candidate, selling)
    }
}

@Composable
internal fun TimeLeft(end: Instant) {
    val urgent = Duration.between(clock.instant(), end) < Duration.ofHours(2)
    Text(
        remaining(end), style = MaterialTheme.typography.bodySmall, fontWeight = if (urgent) FontWeight.Bold else null,
        color = if (urgent) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@Composable
internal fun Heading(text: String, action: String? = null, onAction: () -> Unit = {}) = Row(
    Modifier.fillMaxWidth().padding(start = 16.dp, end = 8.dp, top = 16.dp), verticalAlignment = Alignment.CenterVertically,
) {
    Text(text, Modifier.weight(1f).padding(vertical = 8.dp).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
    if (action != null) TextButton(onAction) { Text(action) }
}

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
        Modifier.size(46.dp).background(colour.copy(alpha = 0.42f), RoundedCornerShape(13.dp)).semantics {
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
internal fun note(candidate: Candidate, selling: Boolean, owner: String? = null): String? = listOfNotNull(
    candidate.card.availabilityReason,
    candidate.owned?.profit?.takeIf { selling }?.let { "${signedMoney(it)} since you bought him" },
    candidate.owned?.offers?.size?.takeIf { it > 0 }?.let { if (it == 1) "1 offer" else "$it offers" },
    "On the market".takeIf { selling && candidate.owned?.listed == true },
    "Needed for a legal line-up".takeIf { selling && candidate.owned?.needed == true },
    "In your squad".takeIf { !selling && candidate.owned != null },
    candidate.listing?.seller?.let { "from $it" },
    owner?.takeIf { candidate.listing?.seller == null }?.let { "owned by $it" },
    candidate.listing?.myOffer?.let { "you bid ${money(it)}" },
).joinToString(" · ").ifEmpty { null }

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

package app.kickscout.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import app.kickscout.data.Candidate
import app.kickscout.score.Factor
import app.kickscout.score.Forecast
import app.kickscout.score.ScoreReport
import app.kickscout.score.ValueModel
import app.kickscout.score.ValueReport
import java.util.Locale
import kotlin.math.roundToInt

/** What the app's numbers would have been worth in the past, and the button that finds out. */
@Composable
internal fun TrackRecord(state: UiState, onCheck: () -> Unit, onBack: () -> Unit) {
    BackHandler(onBack = onBack)
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    val learned = state.learned
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        Row(Modifier.padding(4.dp, 8.dp, 16.dp, 0.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back to Today") }
            Text("How good are the numbers?", style = MaterialTheme.typography.titleLarge)
        }
        Column(Modifier.padding(20.dp, 8.dp, 20.dp, 32.dp), Arrangement.spacedBy(12.dp)) {
            if (learned == null) Text(
                "The app can rebuild its score for past matchdays and compare it with what the players did next. If other weights would have worked better, " +
                    "it uses those from then on. It also learns how market values move.",
            )
            state.learning?.let { (done, all) ->
                LinearProgressIndicator({ if (all == 0) 0f else done / all.toFloat() }, Modifier.fillMaxWidth(), drawStopIndicator = {})
                Text(if (done < all) "Read $done of $all players. Keep the app open." else "Comparing…", color = quiet)
            }
            Button(onCheck, enabled = state.learning == null && state.fresh) { Text(if (learned == null) "Check against the past" else "Check again") }
            Text(
                "Reads the matches and market values of every player, about ${state.snapshot?.candidates?.size?.times(2) ?: 1000} requests. Once a month is plenty." +
                    learned?.let { " Last checked on ${dayLabel((it.at / 86_400_000).toInt())}." }.orEmpty(),
                color = quiet, style = MaterialTheme.typography.bodySmall,
            )
            if (learned != null) {
                Text("Score", style = MaterialTheme.typography.titleMedium)
                learned.score?.let { Score(it) } ?: Text("There are not enough past matchdays yet.")
                Text("Market values", style = MaterialTheme.typography.titleMedium)
                learned.value?.let { Values(it) } ?: Text("There is not enough value history yet.")
            }
        }
    }
}

@Composable
private fun Score(report: ScoreReport) {
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Text("Points per match of the 20 best rated players over their next five matches, on ${report.matchdays} past matchdays:")
    @Composable fun line(label: String, value: Double, strong: Boolean = false) = Row {
        Text(label, Modifier.weight(1f), fontWeight = if (strong) FontWeight.Bold else null)
        Text("${value.roundToInt()}", fontWeight = if (strong) FontWeight.Bold else null)
    }
    line("Rated with the original weights", report.current.topPoints, !report.adopted)
    line("Rated with learned weights", report.learned.topPoints, report.adopted)
    line("Rated by average points alone", report.average.topPoints)
    line("All players", report.everyone)
    val best = if (report.adopted) report.learned else report.current
    Text(
        "Good players also cost more. Above what their price usually buys, the score's picks scored ${signed(best.topExtra)} and those by average points ${signed(report.average.topExtra)}.",
    )
    Text(
        if (report.adopted) "The learned weights ordered the players better on matchdays they had not seen, so the app now uses them:"
        else "The learned weights were not clearly better on matchdays they had not seen, so the app keeps its original ones.",
    )
    if (report.adopted) report.weights.entries.sortedByDescending { it.value }.forEach { (factor, weight) ->
        Row {
            Text(factor.label, Modifier.weight(1f))
            Text("${percent(factor)} → ${(weight * 100).roundToInt()}%")
        }
    }
    if (best.agreement <= report.average.agreement) Text("Average points alone would have ordered the players at least as well, so the score adds nothing to them yet.")
    Text(
        "Agreement with what followed, from 0 (guessing) to 1 (perfect): original ${two(report.current.agreement)}, learned ${two(report.learned.agreement)}, " +
            "average points ${two(report.average.agreement)}. The order counts points and value for money equally. Past injuries and line-up forecasts are not on record, and " +
            "players who left the league are missing, so this is a little too kind.",
        color = quiet, style = MaterialTheme.typography.bodySmall,
    )
}

@Composable
private fun Values(report: ValueReport) {
    Text(
        "Over ${ValueModel.HORIZON} evenings the forecast missed by ${two(report.error)} percentage points on average. " +
            "The best simple rule, \"${report.simpleRule}\", missed by ${two(report.simpleError)}.",
    )
    Text(
        if (report.adopted) "That is better on days it had not seen, so forecasts are shown on Today, in the lists' order and on each player's Value page."
        else "That is not clearly better, so the app shows no forecasts.",
    )
}

private fun percent(factor: Factor) = "${(factor.weight * 100).roundToInt()}"
private fun signed(value: Double) = String.format(Locale.US, "%+d", value.roundToInt()).replace('-', '−')
private fun two(value: Double) = String.format(Locale.US, "%.2f", value)
internal fun change(percent: Double) = String.format(Locale.US, "%+.1f%%", percent).replace('-', '−')

/** Of his value now, what [forecast] means in money. */
internal fun ahead(value: Long, forecast: Forecast) = signedMoney((value * forecast.change / 100).toLong())

@Composable
internal fun ForecastRow(candidate: Candidate, forecast: Forecast, onClick: () -> Unit) = Row(
    Modifier.fillMaxWidth().clickable(onClick = onClick).padding(16.dp, 8.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically,
) {
    Column(Modifier.weight(1f)) {
        Text(candidate.player.name, style = MaterialTheme.typography.titleMedium)
        Text(
            if (candidate.owned != null) "yours, worth ${money(candidate.player.marketValue)}" else "on the market for ${money(candidate.price)}",
            color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium,
        )
    }
    Column(horizontalAlignment = Alignment.End) {
        Text(change(forecast.change), fontWeight = FontWeight.Bold, color = scale(if (forecast.change > 0) 100 else 0))
        Text(ahead(candidate.player.marketValue, forecast), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

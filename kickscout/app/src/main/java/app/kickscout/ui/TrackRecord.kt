package app.kickscout.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.score.Forecast
import app.kickscout.score.ScoreReport
import app.kickscout.score.ValueReport
import java.util.Locale
import kotlin.math.roundToInt

/** What the app's numbers would have been worth in the past, and the button that finds out. */
@Composable
internal fun TrackRecord(state: UiState, onCheck: () -> Unit) {
    val learned = state.learned
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(bottom = 24.dp)) {
        Column(Modifier.padding(16.dp, 8.dp), Arrangement.spacedBy(10.dp)) {
            if (learned == null) Notice("How well would the score have done on past matchdays?", R.drawable.i_insights)
            state.learning?.let { (done, all) ->
                LinearProgressIndicator({ if (all == 0) 0f else done / all.toFloat() }, Modifier.fillMaxWidth(), drawStopIndicator = {})
                Text(if (done < all) "$done / $all · keep the app open" else "Comparing…", color = quiet)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                BigButton(
                    if (learned == null) "Start check" else "Check again", R.drawable.i_refresh, Modifier.weight(1f), if (learned == null) Look.MAIN else Look.SOFT,
                    state.learning == null && state.fresh, onCheck,
                )
                Info(
                    "The check",
                    "Rebuilds the score for past matchdays and compares it with what the players did next. If other weights would clearly have worked better, the app uses those. " +
                        "It also tests whether market values can be forecast.\n\nIt reads every player, about ${state.snapshot?.candidates?.size?.times(2) ?: 1000} requests. Once a month is plenty." +
                        learned?.let { "\n\nLast checked on ${dayLabel((it.at / 86_400_000).toInt())}." }.orEmpty(),
                )
            }
        }
        if (learned != null) {
            Heading("Score", R.drawable.i_star, learned.score?.let(::explain))
            learned.score?.let { Score(it) } ?: Notice("Too few matchdays yet", R.drawable.i_schedule)
            Heading("Market values", R.drawable.i_insights, learned.value?.let(::explain))
            learned.value?.let {
                Column(Modifier.padding(horizontal = 16.dp)) { Verdict(it.adopted, if (it.adopted) "Forecasts on" else "Forecasts off, not reliable") }
            } ?: Notice("Too little history yet", R.drawable.i_schedule)
        }
    }
}

@Composable
private fun Score(report: ScoreReport) = Column(Modifier.padding(horizontal = 12.dp), Arrangement.spacedBy(12.dp)) {
    val best = if (report.adopted) report.learned else report.current
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Tile(R.drawable.i_star, "${best.topPoints.roundToInt()}", "Top 20", Modifier.weight(1f))
        Tile(R.drawable.i_bar_chart, "${report.average.topPoints.roundToInt()}", "By points", Modifier.weight(1f), quiet)
        Tile(R.drawable.i_groups, "${report.everyone.roundToInt()}", "Everyone", Modifier.weight(1f), quiet)
    }
    Column(Modifier.padding(horizontal = 4.dp), Arrangement.spacedBy(10.dp)) {
        Verdict(best.agreement > report.average.agreement, if (best.agreement > report.average.agreement) "Beats average points" else "No better than average points")
        Verdict(report.adopted, if (report.adopted) "Uses learned weights" else "Original weights kept")
    }
    if (report.adopted) report.weights.entries.sortedByDescending { it.value }.forEach { (factor, weight) ->
        Row(Modifier.padding(horizontal = 4.dp), Arrangement.spacedBy(10.dp), Alignment.CenterVertically) {
            Sym(factor.icon, null, 20.dp, quiet)
            Text(factor.short, Modifier.weight(1f))
            Text("${(factor.weight * 100).roundToInt()} → ${(weight * 100).roundToInt()}%", fontWeight = FontWeight.Medium)
        }
    }
}

private fun explain(report: ScoreReport): String {
    val best = if (report.adopted) report.learned else report.current
    return "Points per match over the next five matches, on ${report.matchdays} past matchdays: the 20 players the score rated highest, the 20 with the most average points, and everyone.\n\n" +
        "Good players also cost more. Above what their price usually buys, the score's picks scored ${signed(best.topExtra)} and those by average points ${signed(report.average.topExtra)}.\n\n" +
        "Agreement with what followed, from 0 (guessing) to 1 (perfect): original weights ${two(report.current.agreement)}, learned ${two(report.learned.agreement)}, average points ${two(report.average.agreement)}. " +
        "This counts points and value for money equally.\n\nPast injuries and line-up forecasts are not on record, and players who left the league are missing, so all of this is a little too kind."
}

private fun explain(report: ValueReport) =
    "The forecast missed by ${two(report.error)} percentage points on average. The best simple rule, \"${report.simpleRule}\", missed by ${two(report.simpleError)}.\n\n" +
        if (report.adopted) "That is better on days it had not seen, so forecasts are shown." else "That is not clearly better, so the app shows no forecasts."

private fun signed(value: Double) = String.format(Locale.US, "%+d", value.roundToInt()).replace('-', '−')
private fun two(value: Double) = String.format(Locale.US, "%.2f", value)
internal fun change(percent: Double) = String.format(Locale.US, "%+.1f%%", percent).replace('-', '−')

/** Of his value now, what [forecast] means in money. */
internal fun ahead(value: Long, forecast: Forecast) = signedMoney((value * forecast.change / 100).toLong())

@Composable
internal fun ForecastRow(candidate: Candidate, forecast: Forecast, onClick: () -> Unit) = Panel(Modifier.fillMaxWidth().padding(12.dp, 4.dp), onClick) {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        if (roomy()) Face(candidate, 46.dp)
        Column(Modifier.weight(1f), Arrangement.spacedBy(3.dp)) {
            Text(candidate.player.name, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, maxLines = 1)
            if (candidate.owned != null) Fact(R.drawable.i_groups, money(candidate.player.marketValue), "In your squad, worth ${money(candidate.player.marketValue)}")
            else Fact(R.drawable.i_storefront, money(candidate.price), "On the market for ${money(candidate.price)}")
        }
        Column(horizontalAlignment = Alignment.End) {
            Text(change(forecast.change), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, color = scale(if (forecast.change > 0) 100 else 0))
            Text(ahead(candidate.player.marketValue, forecast), style = MaterialTheme.typography.bodyMedium, color = quiet)
        }
    }
}

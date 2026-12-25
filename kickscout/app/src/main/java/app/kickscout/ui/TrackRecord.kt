package app.kickscout.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import app.kickscout.R
import app.kickscout.data.Candidate
import app.kickscout.data.gain
import app.kickscout.score.Forecast
import app.kickscout.score.ScoreReport
import app.kickscout.score.ValueReport
import java.util.Locale
import kotlin.math.min
import kotlin.math.roundToInt

/** What the app's numbers would have been worth in the past, and the button that finds out. */
@Composable
internal fun TrackRecord(state: UiState, onCheck: () -> Unit) {
    val learned = state.learned
    val about = "Rebuilds the score for past matchdays and compares it with what the players did next. If other weights would clearly have worked better, the app uses those. " +
        "It also tests whether market values can be forecast.\n\nIt reads every player, about ${state.snapshot?.candidates?.size?.times(2) ?: 1000} requests. Once a month is plenty." +
        learned?.let { "\n\nLast checked on ${dayLabel((it.at / 86_400_000).toInt())}." }.orEmpty()
    Column(Modifier.fillMaxSize()) {
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(top = 8.dp, bottom = 24.dp)) {
            if (learned == null) {
                Notice("How well would the score have done on past matchdays? Checking takes a few minutes, and once a month is plenty.", R.drawable.i_insights)
                Box(Modifier.fillMaxWidth().offset(y = (-36).dp), Alignment.Center) { Info("The check", about) }
            } else {
                learned.score?.let { Score(it) } ?: Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth()) { Text("Too few matchdays to check the score", color = quiet) }
                Heading("Market values", learned.value?.let(::explain))
                Verdict(learned.value?.adopted == true, learned.value?.let { if (it.adopted) "Forecasts on" else "Forecasts off, not reliable" } ?: "Too little history yet", 0, 1)
                Row(Modifier.fillMaxWidth().padding(EDGE + 4.dp, 12.dp, 8.dp, 0.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text("Last checked ${dayLabel((learned.at / 86_400_000).toInt())}", Modifier.weight(1f), color = quiet)
                    Info("The check", about)
                }
            }
        }
        Column(Modifier.navigationBarsPadding().padding(EDGE, 8.dp), Arrangement.spacedBy(10.dp)) {
            state.learning?.let { (done, all) ->
                LinearProgressIndicator({ if (all == 0) 0f else done / all.toFloat() }, Modifier.fillMaxWidth(), drawStopIndicator = {})
                Text(if (done < all) "$done of $all · keep the app open" else "Comparing…", Modifier.fillMaxWidth(), color = quiet, textAlign = TextAlign.Center)
            }
            BigButton(
                if (learned == null) "Start check" else "Check again", R.drawable.i_refresh, Modifier.fillMaxWidth(), if (learned == null) Look.MAIN else Look.SOFT,
                state.learning == null && state.fresh, onCheck,
            )
        }
    }
}

/** A verdict: green tick or grey cross, and a few words. */
@Composable
private fun Verdict(good: Boolean, text: String, i: Int, n: Int) = Slice(i, n, inset = 56.dp) {
    val colour = if (good) MaterialTheme.colorScheme.primary else quiet
    Badge(if (good) R.drawable.i_check else R.drawable.i_close, colour, 28.dp)
    Text(text, style = MaterialTheme.typography.titleMedium)
}

@Composable
private fun Score(report: ScoreReport) {
    val best = if (report.adopted) report.learned else report.current
    Panel(Modifier.padding(horizontal = EDGE).fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Points per match of", Modifier.weight(1f).padding(start = 8.dp), color = quiet, style = MaterialTheme.typography.labelLarge)
            Info("Score", explain(report))
        }
        Figures(
            listOf(
                Stat("${best.topPoints.roundToInt()}", "Top 20 score", R.drawable.i_star), Stat("${report.average.topPoints.roundToInt()}", "Top 20 points", R.drawable.i_bar_chart),
                Stat("${report.everyone.roundToInt()}", "Everyone", R.drawable.i_groups),
            ),
        )
    }
    Spacer(Modifier.height(16.dp))
    Verdict(best.agreement > report.average.agreement, if (best.agreement > report.average.agreement) "Beats average points" else "No better than average points", 0, 2)
    Verdict(report.adopted, if (report.adopted) "Uses learned weights" else "Original weights kept", 1, 2)
    if (report.adopted) {
        Heading("Weights", "How much each part counts towards the score: before the check, and now.")
        report.weights.entries.sortedByDescending { it.value }.let { all ->
            all.forEachIndexed { i, (factor, weight) ->
                Slice(i, all.size, inset = 48.dp) {
                    Sym(factor.icon, null, 20.dp, quiet)
                    Text(factor.short, Modifier.weight(1f), style = MaterialTheme.typography.bodyLarge)
                    Text("${(factor.weight * 100).roundToInt()} →", color = quiet, style = MaterialTheme.typography.bodyLarge)
                    Text("${(weight * 100).roundToInt()}%", Modifier.widthIn(min = 40.dp), style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.End)
                }
            }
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
internal fun ForecastRow(candidate: Candidate, forecast: Forecast, i: Int, n: Int, onClick: () -> Unit) = Slice(i, n, onClick, if (roomy()) 68.dp else 16.dp) {
    if (roomy()) Face(candidate, 40.dp)
    Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
        Text(candidate.player.name, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
        if (candidate.owned != null) Fact(R.drawable.i_groups, money(candidate.player.marketValue), "In your squad, worth ${money(candidate.player.marketValue)}")
        else Fact(R.drawable.i_storefront, money(candidate.price), "On the market for ${money(candidate.price)}")
    }
    Column(horizontalAlignment = Alignment.End) {
        Text(change(forecast.change), style = MaterialTheme.typography.titleMedium, color = gain(forecast.change > 0))
        Text(ahead(candidate.player.marketValue, forecast), color = quiet)
    }
}

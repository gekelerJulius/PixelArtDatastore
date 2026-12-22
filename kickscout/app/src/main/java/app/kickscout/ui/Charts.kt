package app.kickscout.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import app.kickscout.data.ValuePointDto
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** Room for the value labels, so that the line never runs through them. */
private val GUTTER = 48.dp
private val DAY = DateTimeFormatter.ofPattern("d MMM", Locale.ENGLISH)
internal fun dayLabel(epochDay: Int): String = LocalDate.ofEpochDay(epochDay.toLong()).format(DAY)

/** Market value over time. Tap or drag picks a day; the caller prints it above, where no finger covers it. */
@Composable
fun ValueChart(points: List<ValuePointDto>, selected: Int?, onSelect: (Int) -> Unit) {
    val line = MaterialTheme.colorScheme.primary
    val grid = MaterialTheme.colorScheme.outlineVariant
    val surface = MaterialTheme.colorScheme.surface
    val measurer = rememberTextMeasurer()
    val style = MaterialTheme.typography.labelSmall.copy(color = MaterialTheme.colorScheme.onSurfaceVariant)
    val low = points.minOf { it.value }
    val high = points.maxOf { it.value }
    fun Modifier.pick() = pointerInput(points) {
        detectTapGestures { onSelect(index(it.x - GUTTER.toPx(), size.width - GUTTER.toPx(), points.size)) }
    }.pointerInput(points) {
        detectHorizontalDragGestures { change, _ -> onSelect(index(change.position.x - GUTTER.toPx(), size.width - GUTTER.toPx(), points.size)) }
    }
    Canvas(
        Modifier.fillMaxWidth().height(200.dp).pick().semantics {
            contentDescription = "Market value from ${money(points.first().value)} to ${money(points.last().value)}, " +
                "lowest ${money(low)}, highest ${money(high)}"
        },
    ) {
        val top = 16.dp.toPx()
        val bottom = size.height - 24.dp.toPx()
        val range = max(high - low, 1L).toFloat()
        val left = GUTTER.toPx()
        fun x(i: Int) = left + (size.width - left) * i / max(points.size - 1, 1)
        fun y(value: Long) = bottom - (bottom - top) * (value - low) / range
        for (value in setOf(low, high)) {
            drawLine(grid, Offset(left, y(value)), Offset(size.width, y(value)), 1.dp.toPx())
            label(measurer, money(value), 0f, y(value) - 8.dp.toPx(), style)
        }
        val path = Path().apply { points.forEachIndexed { i, p -> if (i == 0) moveTo(x(i), y(p.value)) else lineTo(x(i), y(p.value)) } }
        drawPath(path, line, style = Stroke(2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round))
        val at = selected?.coerceIn(points.indices) ?: points.lastIndex
        if (selected != null) drawLine(style.color, Offset(x(at), top), Offset(x(at), bottom), 1.dp.toPx())
        val dot = Offset(x(at).coerceAtMost(size.width - 5.dp.toPx()), y(points[at].value))
        drawCircle(surface, 6.dp.toPx(), dot)
        drawCircle(line, 4.dp.toPx(), dot)
        label(measurer, dayLabel(points.first().day), left, bottom + 6.dp.toPx(), style)
        label(measurer, dayLabel(points.last().day), size.width, bottom + 6.dp.toPx(), style)
    }
}

/** Points per matchday, one bar each. Bars grow down from zero for the rare negative score. */
@Composable
fun PointsChart(days: List<Int>, points: List<Int>, average: Int, selected: Int?, onSelect: (Int) -> Unit) {
    val bar = MaterialTheme.colorScheme.primary
    val grid = MaterialTheme.colorScheme.outlineVariant
    val measurer = rememberTextMeasurer()
    val style = MaterialTheme.typography.labelSmall.copy(color = MaterialTheme.colorScheme.onSurfaceVariant)
    val high = max(points.max(), max(average, 1))
    val low = min(points.min(), 0)
    Canvas(
        Modifier.fillMaxWidth().height(160.dp)
            .pointerInput(days) { detectTapGestures { onSelect((it.x / size.width * days.size).toInt().coerceIn(days.indices)) } }
            .semantics { contentDescription = "Points in ${days.size} matches, average $average, best ${points.max()}" },
    ) {
        val top = 4.dp.toPx()
        val bottom = size.height - 20.dp.toPx()
        fun y(value: Int) = bottom - (bottom - top) * (value - low) / (high - low).toFloat()
        val slot = size.width / days.size
        val width = min(slot - 2.dp.toPx(), 20.dp.toPx())
        val corner = CornerRadius(min(4.dp.toPx(), width / 2))
        points.forEachIndexed { i, value ->
            if (value == 0) return@forEachIndexed
            val from = min(y(value), y(0))
            drawRoundRect(
                bar.copy(alpha = if (selected == null || selected == i) 1f else 0.4f),
                Offset(slot * i + (slot - width) / 2, from), Size(width, max(y(value), y(0)) - from), corner,
            )
        }
        drawLine(grid, Offset(0f, y(0)), Offset(size.width, y(0)), 1.dp.toPx())
        drawLine(style.color, Offset(0f, y(average)), Offset(size.width, y(average)), 1.dp.toPx())
        label(measurer, "Matchday ${days.first()}", 0f, bottom + 4.dp.toPx(), style)
        if (days.size > 1) label(measurer, "${days.last()}", size.width, bottom + 4.dp.toPx(), style)
    }
}

private fun index(x: Float, width: Float, count: Int) = (x / width * (count - 1)).roundToInt().coerceIn(0, count - 1)

/** Text at [x], pushed inside the canvas where it would stick out. */
private fun DrawScope.label(measurer: TextMeasurer, text: String, x: Float, y: Float, style: TextStyle) {
    val layout = measurer.measure(text, style)
    drawText(layout, topLeft = Offset(x.coerceAtMost(size.width - layout.size.width).coerceAtLeast(0f), y.coerceAtLeast(0f)))
}

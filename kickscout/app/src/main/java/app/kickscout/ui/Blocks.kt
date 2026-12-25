package app.kickscout.ui

import androidx.annotation.DrawableRes
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kickscout.R
import kotlin.math.min

/* What every screen is built from; the rules are in Theme.kt. */

/** The one margin. */
internal val EDGE = 16.dp

@Composable
internal fun Sym(@DrawableRes icon: Int, description: String? = null, size: Dp = 20.dp, tint: Color = LocalContentColor.current) =
    Icon(painterResource(icon), description, Modifier.size(size), tint)

/** An icon with its number. [meaning] is what a screen reader says instead, since it cannot see the icon. */
@Composable
internal fun Fact(@DrawableRes icon: Int, text: String, meaning: String, tint: Color = quiet, style: TextStyle = MaterialTheme.typography.bodyMedium) = Row(
    Modifier.clearAndSetSemantics { contentDescription = meaning }, Arrangement.spacedBy(3.dp), Alignment.CenterVertically,
) {
    Sym(icon, null, 15.dp, tint)
    // Shrinks rather than cutting, see Figures.
    if (text.isNotEmpty()) BasicText(text, style = style.copy(tint), maxLines = 1, overflow = TextOverflow.Ellipsis, autoSize = TextAutoSize.StepBased(9.sp, style.fontSize, 0.5.sp))
}

@Composable
internal fun Panel(modifier: Modifier = Modifier, onClick: (() -> Unit)? = null, padding: Dp = 16.dp, content: @Composable ColumnScope.() -> Unit) = Column(
    modifier.clip(MaterialTheme.shapes.large).background(MaterialTheme.colorScheme.surfaceContainer)
        .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier).padding(padding),
    content = content,
)

/** Row [i] of a group of [n]: the group's corners at its ends, a hairline in between. Made for lazy lists, where nothing can go around the rows. */
@Composable
internal fun Slice(i: Int, n: Int, onClick: (() -> Unit)? = null, inset: Dp = 16.dp, content: @Composable RowScope.() -> Unit) {
    val top = if (i == 0) 20.dp else 0.dp
    val bottom = if (i == n - 1) 20.dp else 0.dp
    val line = MaterialTheme.colorScheme.outlineVariant
    Row(
        Modifier.padding(horizontal = EDGE).fillMaxWidth().clip(RoundedCornerShape(top, top, bottom, bottom)).background(MaterialTheme.colorScheme.surfaceContainer)
            .drawBehind { if (i > 0) drawLine(line, Offset(inset.toPx(), 0f), Offset(size.width - 16.dp.toPx(), 0f), 1.dp.toPx()) }
            .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier).heightIn(min = 56.dp).padding(16.dp, 11.dp),
        Arrangement.spacedBy(12.dp), Alignment.CenterVertically, content,
    )
}

internal enum class Look { MAIN, SOFT, DANGER }

@Composable
internal fun BigButton(text: String, @DrawableRes icon: Int?, modifier: Modifier = Modifier, look: Look = Look.MAIN, enabled: Boolean = true, onClick: () -> Unit) = Button(
    onClick, modifier.heightIn(min = 54.dp), enabled, RoundedCornerShape(16.dp),
    when (look) {
        Look.MAIN -> ButtonDefaults.buttonColors()
        Look.SOFT -> ButtonDefaults.buttonColors(MaterialTheme.colorScheme.surfaceContainerHigh, MaterialTheme.colorScheme.onSurface)
        Look.DANGER -> ButtonDefaults.buttonColors(MaterialTheme.colorScheme.errorContainer, MaterialTheme.colorScheme.onErrorContainer)
    },
    contentPadding = PaddingValues(16.dp, 8.dp),
) {
    if (icon != null) Sym(icon, null, 20.dp)
    Text(text, Modifier.padding(start = if (icon == null) 0.dp else 8.dp), style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
}

/** A round filter or choice, quiet until it is on. */
@Composable
internal fun Chip(on: Boolean, onClick: () -> Unit, modifier: Modifier = Modifier, role: Role = Role.Checkbox, content: @Composable () -> Unit) = Row(
    modifier.minimumInteractiveComponentSize().heightIn(min = 38.dp).clip(CircleShape)
        .background(if (on) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainer)
        .clickable(role = role, onClick = onClick).semantics { selected = on }.padding(horizontal = 14.dp),
    Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally), Alignment.CenterVertically,
) {
    CompositionLocalProvider(
        LocalContentColor provides if (on) MaterialTheme.colorScheme.onSecondaryContainer else MaterialTheme.colorScheme.onSurface,
        LocalTextStyle provides MaterialTheme.typography.labelLarge, content = content,
    )
}

/** One figure of [Stats]: number, one word, and an icon to find it by. */
internal class Stat(val value: String, val label: String, @param:DrawableRes val icon: Int? = null, val tint: Color? = null)

/** Figures side by side in one card; two to a row where large text would cut them off. */
@Composable
internal fun Stats(stats: List<Stat>, modifier: Modifier = Modifier) = Panel(modifier.padding(horizontal = EDGE).fillMaxWidth(), padding = 8.dp) { Figures(stats) }

@Composable
internal fun Figures(stats: List<Stat>, ink: Color = MaterialTheme.colorScheme.onSurface, faint: Color = quiet) = Column {
    stats.chunked(if (roomy()) 4 else 2).forEach { row ->
        Row {
            row.forEach { stat ->
                Column(Modifier.weight(1f).padding(4.dp, 8.dp).semantics(mergeDescendants = true) { }, Arrangement.spacedBy(2.dp), Alignment.CenterHorizontally) {
                    if (stat.icon != null) Box(Modifier.padding(bottom = 4.dp)) { Sym(stat.icon, null, 20.dp, stat.tint ?: faint) }
                    // Shrinks rather than cutting: "€114.9" without its M is a wrong number.
                    BasicText(
                        stat.value, style = MaterialTheme.typography.titleMedium.copy(stat.tint ?: ink), maxLines = 1,
                        autoSize = TextAutoSize.StepBased(8.sp, MaterialTheme.typography.titleMedium.fontSize, 0.5.sp),
                    )
                    Text(stat.label, color = faint, style = MaterialTheme.typography.labelMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

/** 0..100 as a ring around its number. */
@Composable
internal fun Ring(value: Int, colour: Color, description: String, size: Dp = 46.dp, text: String = "$value", ink: Color = MaterialTheme.colorScheme.onSurface) {
    val track = MaterialTheme.colorScheme.surfaceContainerHighest
    val style = if (size > 60.dp) MaterialTheme.typography.headlineSmall else MaterialTheme.typography.titleSmall
    Box(
        Modifier.size(size).drawBehind {
            val stroke = Stroke(this.size.width * 0.085f, cap = StrokeCap.Round)
            val inset = stroke.width / 2
            val area = Size(this.size.width - stroke.width, this.size.height - stroke.width)
            drawCircle(track, area.width / 2, style = stroke)
            drawArc(colour, -90f, value.coerceIn(0, 100) * 3.6f, false, Offset(inset, inset), area, style = stroke)
        }.clearAndSetSemantics { contentDescription = description },
        Alignment.Center,
    ) {
        // In dp, because the ring does not grow with the user's text size.
        Text(text, style = style.copy(fontSize = with(LocalDensity.current) { (size * 0.33f).toSp() }), color = ink, maxLines = 1)
    }
}

@Composable
internal fun Segments(options: List<Pair<Int, String>>, chosen: Int, modifier: Modifier = Modifier, onChoose: (Int) -> Unit) = BoxWithConstraints(
    modifier.padding(horizontal = EDGE).fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh).padding(3.dp),
) {
    val width = maxWidth / options.size
    val x by animateDpAsState(width * chosen, label = "segment")
    Box(Modifier.offset { IntOffset(x.roundToPx(), 0) }.width(width).height(42.dp).shadow(1.dp, RoundedCornerShape(11.dp)).background(thumb, RoundedCornerShape(11.dp)))
    Row {
        options.forEachIndexed { i, (icon, label) ->
            val on = i == chosen
            val colour = if (on) MaterialTheme.colorScheme.onSurface else quiet
            Row(
                Modifier.weight(1f).height(42.dp).clip(RoundedCornerShape(11.dp)).clickable(role = Role.Tab) { onChoose(i) }.semantics { selected = on }.padding(horizontal = 4.dp),
                Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally), Alignment.CenterVertically,
            ) {
                // Two fit with both, four with their names, and four in large text with icons only.
                val named = options.size < 3 || roomy()
                if (options.size < 3 && roomy() || !named) Sym(icon, if (named) null else label, 18.dp, colour)
                if (named) Text(label, color = colour, style = MaterialTheme.typography.labelLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
        }
    }
}

@Composable
internal fun Heading(text: String, info: String? = null, onAll: (() -> Unit)? = null) = Row(
    Modifier.fillMaxWidth().padding(start = EDGE + 4.dp, end = 8.dp, top = 16.dp).heightIn(min = 48.dp), verticalAlignment = Alignment.CenterVertically,
) {
    Text(text, Modifier.weight(1f).semantics { heading() }, style = MaterialTheme.typography.titleLarge)
    if (info != null) Info(text, info)
    if (onAll != null) IconButton(onAll) { Sym(R.drawable.i_chevron_right, "All: $text", 24.dp, quiet) }
}

/** Where the sentences live. */
@Composable
internal fun Info(title: String, text: String) {
    var open by remember { mutableStateOf(false) }
    IconButton({ open = true }) { Sym(R.drawable.i_info, "About: $title", 20.dp, quiet) }
    if (open) Sheet({ open = false }) {
        Column(Modifier.verticalScroll(rememberScrollState()).padding(24.dp, 0.dp, 24.dp, 24.dp), Arrangement.spacedBy(12.dp)) {
            Text(title, style = MaterialTheme.typography.headlineSmall)
            Text(text, color = quiet, style = MaterialTheme.typography.bodyLarge)
            BigButton("Got it", null, Modifier.fillMaxWidth().padding(top = 8.dp), Look.SOFT) { open = false }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun Sheet(onClose: () -> Unit, content: @Composable ColumnScope.() -> Unit) = ModalBottomSheet(
    onClose, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true), containerColor = MaterialTheme.colorScheme.background, content = content,
)

/** An empty page: what is missing and, where there is one, the way out. */
@Composable
internal fun Notice(text: String, @DrawableRes icon: Int, action: String? = null, onAction: () -> Unit = {}) = Column(
    Modifier.fillMaxWidth().padding(40.dp, 48.dp), Arrangement.spacedBy(16.dp), Alignment.CenterHorizontally,
) {
    Badge(icon, quiet, 64.dp)
    Text(text, color = quiet, style = MaterialTheme.typography.bodyLarge, textAlign = TextAlign.Center)
    if (action != null) BigButton(action, null, look = Look.SOFT, onClick = onAction)
}

/** A line that has to be seen: something is wrong. */
@Composable
internal fun Problem(text: String, modifier: Modifier = Modifier) = Row(
    modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium).background(MaterialTheme.colorScheme.errorContainer).padding(14.dp, 11.dp),
    Arrangement.spacedBy(10.dp), Alignment.CenterVertically,
) {
    Sym(R.drawable.i_warning, null, 18.dp, MaterialTheme.colorScheme.onErrorContainer)
    Text(text, color = MaterialTheme.colorScheme.onErrorContainer, style = MaterialTheme.typography.labelLarge)
}

/** An icon on a tinted disc. */
@Composable
internal fun Badge(@DrawableRes icon: Int, colour: Color, size: Dp = 40.dp) =
    Box(Modifier.size(size).background(colour.copy(alpha = 0.14f), CircleShape), Alignment.Center) { Sym(icon, null, size / 2, colour) }

/** Grey shapes where the content will be, so that nothing jumps when it arrives. */
@Composable
internal fun Skeleton() {
    val alpha by rememberInfiniteTransition(label = "loading").animateFloat(1f, 0.45f, infiniteRepeatable(tween(900), RepeatMode.Reverse), label = "loading")
    Column(Modifier.fillMaxSize().clearAndSetSemantics { contentDescription = "Loading" }.graphicsLayer { this.alpha = alpha }.padding(EDGE, 8.dp), Arrangement.spacedBy(12.dp)) {
        listOf(168.dp, 84.dp, 136.dp, 204.dp).forEach { Box(Modifier.fillMaxWidth().height(it).background(MaterialTheme.colorScheme.surfaceContainer, MaterialTheme.shapes.large)) }
    }
}

/** Lets a page rise into place instead of snapping. */
@Composable
internal fun Modifier.arriving(key: Any? = Unit): Modifier {
    val shown = remember(key) { Animatable(0f) }
    LaunchedEffect(key) { shown.animateTo(1f, tween(220)) }
    return graphicsLayer { alpha = shown.value; translationY = (1 - shown.value) * 10.dp.toPx() }
}

/** A page of its own over the tabs. */
@Composable
internal fun SubPage(title: String, onBack: () -> Unit, content: @Composable () -> Unit) = Scaffold(
    topBar = {
        Row(Modifier.background(MaterialTheme.colorScheme.background).statusBarsPadding().fillMaxWidth().padding(4.dp, 4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onBack) { Sym(R.drawable.i_arrow_back, "Back", 24.dp) }
            Text(title, Modifier.padding(start = 4.dp).semantics { heading() }, style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    },
) { Box(Modifier.fillMaxSize().padding(it).arriving()) { content() } }

/** The last question before something is sent. */
@Composable
internal fun Confirm(title: String, text: String, yes: String, onClose: () -> Unit, danger: Boolean = false, onYes: () -> Unit) = AlertDialog(
    onClose,
    {
        Button(
            { onClose(); onYes() },
            colors = if (danger) ButtonDefaults.buttonColors(MaterialTheme.colorScheme.error, MaterialTheme.colorScheme.surfaceContainerLowest) else ButtonDefaults.buttonColors(),
        ) { Text(yes) }
    },
    dismissButton = { TextButton(onClose) { Text("Cancel", color = MaterialTheme.colorScheme.onSurface) } },
    title = { Text(title) }, text = { Text(text, style = MaterialTheme.typography.bodyLarge) },
)

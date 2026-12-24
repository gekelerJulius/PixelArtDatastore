package app.kickscout.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kickscout.R

/*
 * What every screen is built from. The rule: a number with an icon, one word at most, and whatever
 * needs a sentence goes behind an (i).
 */

internal val quiet @Composable get() = MaterialTheme.colorScheme.onSurfaceVariant

@Composable
internal fun Sym(@DrawableRes icon: Int, description: String? = null, size: Dp = 20.dp, tint: Color = LocalContentColor.current) =
    Icon(painterResource(icon), description, Modifier.size(size), tint)

/** An icon with its number. [meaning] is what a screen reader says instead, since it cannot see the icon. */
@Composable
internal fun Fact(@DrawableRes icon: Int, text: String, meaning: String, tint: Color = quiet, style: TextStyle = MaterialTheme.typography.bodyMedium) = Row(
    Modifier.clearAndSetSemantics { contentDescription = meaning }, Arrangement.spacedBy(3.dp), Alignment.CenterVertically,
) {
    Sym(icon, null, 16.dp, tint)
    Text(text, color = tint, style = style, maxLines = 1)
}

@Composable
internal fun Panel(modifier: Modifier = Modifier, onClick: (() -> Unit)? = null, content: @Composable ColumnScope.() -> Unit) = Column(
    modifier.clip(RoundedCornerShape(20.dp)).background(MaterialTheme.colorScheme.surfaceContainer)
        .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier).padding(14.dp),
    content = content,
)

internal enum class Look { MAIN, SOFT, DANGER }

@Composable
internal fun BigButton(text: String, @DrawableRes icon: Int, modifier: Modifier = Modifier, look: Look = Look.MAIN, enabled: Boolean = true, onClick: () -> Unit) = Button(
    onClick, modifier.heightIn(min = 58.dp), enabled, RoundedCornerShape(18.dp),
    when (look) {
        Look.MAIN -> ButtonDefaults.buttonColors()
        Look.SOFT -> ButtonDefaults.buttonColors(MaterialTheme.colorScheme.secondaryContainer, MaterialTheme.colorScheme.onSecondaryContainer)
        Look.DANGER -> ButtonDefaults.buttonColors(MaterialTheme.colorScheme.errorContainer, MaterialTheme.colorScheme.onErrorContainer)
    },
    contentPadding = PaddingValues(14.dp, 10.dp),
) {
    Sym(icon, null, 24.dp)
    Text(text, Modifier.padding(start = 10.dp), style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
}

/** A square button that is only an icon, as tall as a [BigButton]. */
@Composable
internal fun SideButton(@DrawableRes icon: Int, description: String, on: Boolean = false, onClick: () -> Unit) = Box(
    Modifier.size(58.dp).clip(RoundedCornerShape(18.dp))
        .background(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondaryContainer).clickable(role = Role.Button, onClick = onClick),
    Alignment.Center,
) { Sym(icon, description, 26.dp, if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSecondaryContainer) }

/** One figure: icon, number, one word. */
@Composable
internal fun Tile(@DrawableRes icon: Int, value: String, label: String, modifier: Modifier = Modifier, tint: Color = MaterialTheme.colorScheme.primary) = Column(
    modifier.clip(RoundedCornerShape(18.dp)).background(MaterialTheme.colorScheme.surfaceContainer).padding(6.dp, 12.dp).semantics(mergeDescendants = true) { },
    Arrangement.spacedBy(2.dp), Alignment.CenterHorizontally,
) {
    Sym(icon, null, 22.dp, tint)
    // Shrinks rather than cutting: "€114.9" without its M is a wrong number.
    Text(
        value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, maxLines = 1,
        autoSize = TextAutoSize.StepBased(8.sp, MaterialTheme.typography.titleMedium.fontSize, 0.5.sp),
    )
    Text(label, color = quiet, style = MaterialTheme.typography.labelMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
}

/** Tiles of equal width; two to a row where large text would cut them off. */
@Composable
internal fun Tiles(modifier: Modifier = Modifier, tiles: List<@Composable (Modifier) -> Unit>) = Column(modifier, Arrangement.spacedBy(8.dp)) {
    tiles.chunked(if (roomy()) 4 else 2).forEach { row -> Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { row.forEach { it(Modifier.weight(1f)) } } }
}

@Composable
internal fun Segments(options: List<Pair<Int, String>>, chosen: Int, modifier: Modifier = Modifier, onChoose: (Int) -> Unit) = Row(
    modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp)).background(MaterialTheme.colorScheme.surfaceContainer).padding(4.dp), Arrangement.spacedBy(4.dp),
) {
    options.forEachIndexed { i, (icon, label) ->
        val on = i == chosen
        val colour = if (on) MaterialTheme.colorScheme.onSecondaryContainer else quiet
        Row(
            Modifier.weight(if (on && options.size >= 4) 1.6f else 1f).heightIn(min = 48.dp).clip(RoundedCornerShape(15.dp))
                .background(if (on) MaterialTheme.colorScheme.secondaryContainer else Color.Transparent)
                .clickable(role = Role.Tab) { onChoose(i) }.semantics { selected = on }.padding(horizontal = 6.dp),
            Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally), Alignment.CenterVertically,
        ) {
            // With four options there is only room for the icons, plus the name of the open one.
            val named = options.size < 4 || on && roomy()
            Sym(icon, if (named) null else label, 22.dp, colour)
            if (named) Text(label, color = colour, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
internal fun Heading(text: String, @DrawableRes icon: Int, info: String? = null, onAll: (() -> Unit)? = null) = Row(
    Modifier.fillMaxWidth().padding(start = 18.dp, end = 8.dp, top = 14.dp).heightIn(min = 48.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically,
) {
    Sym(icon, null, 24.dp, MaterialTheme.colorScheme.primary)
    Text(text, Modifier.weight(1f).semantics { heading() }, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
    if (info != null) Info(text, info)
    if (onAll != null) IconButton(onAll) { Sym(R.drawable.i_chevron_right, "All: $text", 28.dp) }
}

/** Where the sentences live. */
@Composable
internal fun Info(title: String, text: String) {
    var open by remember { mutableStateOf(false) }
    IconButton({ open = true }) { Sym(R.drawable.i_info, "About: $title", 22.dp, quiet) }
    if (open) AlertDialog({ open = false }, { TextButton({ open = false }) { Text("OK") } }, title = { Text(title) }, text = { Text(text) })
}

@Composable
internal fun Notice(text: String, @DrawableRes icon: Int = R.drawable.i_info, colour: Color = quiet) = Column(
    Modifier.fillMaxWidth().padding(32.dp, 24.dp), Arrangement.spacedBy(10.dp), Alignment.CenterHorizontally,
) {
    Sym(icon, null, 34.dp, colour)
    Text(text, color = colour, textAlign = TextAlign.Center)
}

/** A verdict: green tick or grey cross, and a few words. */
@Composable
internal fun Verdict(good: Boolean, text: String) = Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
    val colour = if (good) MaterialTheme.colorScheme.primary else quiet
    Box(Modifier.size(34.dp).background(colour.copy(alpha = 0.18f), CircleShape), Alignment.Center) { Sym(if (good) R.drawable.i_check else R.drawable.i_close, null, 20.dp, colour) }
    Text(text, style = MaterialTheme.typography.titleMedium)
}

/** A page of its own over the tabs. */
@Composable
internal fun SubPage(title: String, onBack: () -> Unit, content: @Composable () -> Unit) = Scaffold(
    topBar = {
        Row(Modifier.background(MaterialTheme.colorScheme.surface).statusBarsPadding().fillMaxWidth().padding(4.dp, 6.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onBack) { Sym(R.drawable.i_arrow_back, "Back", 26.dp) }
            Text(title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
        }
    },
) { Box(Modifier.fillMaxSize().padding(it)) { content() } }

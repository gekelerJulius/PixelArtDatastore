package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ProvideTextStyle
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import app.kickscout.R
import app.kickscout.data.gain

/*
 * The design in five rules.
 *  1. Surfaces are neutral. Green is for what can be pressed or is switched on, green and red text for
 *     gains and losses, the scale for scores. Nothing is coloured to look nice.
 *  2. One margin (16), one step (4 / 8), three radii (12 controls, 20 groups, round chips).
 *  3. Things of a kind share one group with hairlines between them; a card of its own is something else.
 *  4. One number per block is large. Digits are equally wide, so columns line up.
 *  5. A row answers "who, how much, how good". Everything else is one tap away.
 */

private val Dark = darkColorScheme(
    primary = Color(0xFF4ADE94), onPrimary = Color(0xFF04210F),
    secondary = Color(0xFF4ADE94), secondaryContainer = Color(0xFF173427), onSecondaryContainer = Color(0xFF9CF2C5),
    background = Color(0xFF0C0E10), onBackground = Color(0xFFF2F4F5),
    surface = Color(0xFF0C0E10), onSurface = Color(0xFFF2F4F5), onSurfaceVariant = Color(0xFF9BA4AC),
    surfaceContainerLowest = Color(0xFF0C0E10), surfaceContainerLow = Color(0xFF0C0E10), surfaceContainer = Color(0xFF16191C),
    surfaceContainerHigh = Color(0xFF1C2024), surfaceContainerHighest = Color(0xFF2A2F35),
    outline = Color(0xFF59626A), outlineVariant = Color(0xFF252A2F),
    error = Color(0xFFFF8475), errorContainer = Color(0xFF43201C), onErrorContainer = Color(0xFFFFB4A9),
)
private val Light = lightColorScheme(
    primary = Color(0xFF08774A), onPrimary = Color.White,
    secondary = Color(0xFF08774A), secondaryContainer = Color(0xFFDDF3E7), onSecondaryContainer = Color(0xFF064D30),
    background = Color(0xFFF4F5F7), onBackground = Color(0xFF0E1113),
    surface = Color(0xFFF4F5F7), onSurface = Color(0xFF0E1113), onSurfaceVariant = Color(0xFF5C656D),
    surfaceContainerLowest = Color.White, surfaceContainerLow = Color(0xFFF4F5F7), surfaceContainer = Color.White,
    surfaceContainerHigh = Color(0xFFE9EBEE), surfaceContainerHighest = Color(0xFFE1E4E8),
    outline = Color(0xFF8A939B), outlineVariant = Color(0xFFE7E9EC),
    error = Color(0xFFBF3427), errorContainer = Color(0xFFFCE4E0), onErrorContainer = Color(0xFF8C2015),
)

/** The colours that say something. Each theme has its own, because text in them has to stay readable. */
private class Tones(val low: Color, val middle: Color, val high: Color, val thumb: Color)
private val DarkTones = Tones(Color(0xFFFF7567), Color(0xFFF3B843), Color(0xFF4ADE94), Color(0xFF343A41))
private val LightTones = Tones(Color(0xFFC43D2F), Color(0xFFDB9A1E), Color(0xFF108A57), Color.White)
private val LocalTones = staticCompositionLocalOf { DarkTones }

private val Inter = FontFamily(
    Font(R.font.inter_regular, FontWeight.Normal), Font(R.font.inter_medium, FontWeight.Medium), Font(R.font.inter_semibold, FontWeight.SemiBold),
)

private fun type(size: Int, line: Int, weight: FontWeight, tracking: Double = 0.0) =
    TextStyle(fontFamily = Inter, fontSize = size.sp, lineHeight = line.sp, fontWeight = weight, letterSpacing = tracking.em, fontFeatureSettings = "tnum")

private val Type = Typography(
    displayLarge = type(56, 60, FontWeight.SemiBold, -0.03), displayMedium = type(44, 48, FontWeight.SemiBold, -0.03), displaySmall = type(36, 42, FontWeight.SemiBold, -0.03),
    headlineLarge = type(30, 36, FontWeight.SemiBold, -0.02), headlineMedium = type(26, 32, FontWeight.SemiBold, -0.02), headlineSmall = type(22, 28, FontWeight.SemiBold, -0.02),
    titleLarge = type(19, 24, FontWeight.SemiBold, -0.015), titleMedium = type(16, 21, FontWeight.SemiBold, -0.01), titleSmall = type(14, 19, FontWeight.SemiBold, -0.005),
    bodyLarge = type(16, 23, FontWeight.Normal, -0.01), bodyMedium = type(14, 20, FontWeight.Normal, -0.005), bodySmall = type(12, 16, FontWeight.Normal),
    labelLarge = type(14, 19, FontWeight.Medium, -0.005), labelMedium = type(12, 16, FontWeight.Medium), labelSmall = type(11, 14, FontWeight.Medium, 0.01),
)

private val Corners = Shapes(
    extraSmall = RoundedCornerShape(12.dp), small = RoundedCornerShape(12.dp), medium = RoundedCornerShape(12.dp),
    large = RoundedCornerShape(20.dp), extraLarge = RoundedCornerShape(28.dp),
)

@Composable
fun KickScoutTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) =
    CompositionLocalProvider(LocalTones provides if (dark) DarkTones else LightTones) {
        MaterialTheme(if (dark) Dark else Light, shapes = Corners, typography = Type) {
            ProvideTextStyle(Type.bodyMedium, content)
        }
    }

/** Red over amber to green for 0..100. The number is always printed beside it: colour alone is not readable by all. */
@Composable
@ReadOnlyComposable
fun scale(value: Int): Color = LocalTones.current.run { if (value < 50) lerp(low, middle, value / 50f) else lerp(middle, high, (value - 50) / 50f) }

@Composable
@ReadOnlyComposable
internal fun gain(good: Boolean): Color = if (good) LocalTones.current.high else LocalTones.current.low

/** What slides under the chosen segment. */
internal val thumb @Composable @ReadOnlyComposable get() = LocalTones.current.thumb
internal val quiet @Composable @ReadOnlyComposable get() = MaterialTheme.colorScheme.onSurfaceVariant
/** The pitch, the same by day and night. */
internal val PITCH = Brush.linearGradient(listOf(Color(0xFF11724A), Color(0xFF0A4730)))

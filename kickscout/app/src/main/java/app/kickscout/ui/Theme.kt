package app.kickscout.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp

private val Dark = darkColorScheme(
    primary = Color(0xFF5FD39A), onPrimary = Color(0xFF00391F),
    secondary = Color(0xFF5FD39A), secondaryContainer = Color(0xFF254034), onSecondaryContainer = Color(0xFFCDE9DA),
    background = Color(0xFF101614), onBackground = Color(0xFFE2E9E5),
    surface = Color(0xFF101614), onSurface = Color(0xFFE2E9E5), onSurfaceVariant = Color(0xFFA3B0AA),
    surfaceContainerLow = Color(0xFF17201D), surfaceContainer = Color(0xFF1B2521),
    surfaceContainerHigh = Color(0xFF24302B), surfaceContainerHighest = Color(0xFF2E3B35),
    outlineVariant = Color(0xFF35433D), error = Color(0xFFFF9A8A), errorContainer = Color(0xFF6B2A22), onErrorContainer = Color(0xFFFFDAD4),
)
private val Light = lightColorScheme(
    primary = Color(0xFF0B6B43), onPrimary = Color.White,
    secondary = Color(0xFF0B6B43), secondaryContainer = Color(0xFFCFE9DB), onSecondaryContainer = Color(0xFF0A2F1E),
    background = Color(0xFFF5F8F6), onBackground = Color(0xFF16201B),
    surface = Color(0xFFF5F8F6), onSurface = Color(0xFF16201B), onSurfaceVariant = Color(0xFF52605A),
    surfaceContainerLow = Color.White, surfaceContainer = Color(0xFFEAF0ED),
    surfaceContainerHigh = Color(0xFFE2EAE6), surfaceContainerHighest = Color(0xFFD7E1DC),
    outlineVariant = Color(0xFFCAD5CF), error = Color(0xFFB3261E), errorContainer = Color(0xFFFFDAD4), onErrorContainer = Color(0xFF6B1410),
)

@Composable
fun KickScoutTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) =
    MaterialTheme(if (dark) Dark else Light, content = content)

private val Bad = Color(0xFFD9583F)
private val Middling = Color(0xFFD9A62E)
private val Good = Color(0xFF2FA86B)

/** Red to green for 0..100. The number is always printed beside it: colour alone is not readable by all. */
fun scale(value: Int): Color =
    if (value < 50) lerp(Bad, Middling, value / 50f) else lerp(Middling, Good, (value - 50) / 50f)

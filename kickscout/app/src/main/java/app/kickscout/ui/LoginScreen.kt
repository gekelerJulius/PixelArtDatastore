package app.kickscout.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.autofill.ContentType
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentType
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import app.kickscout.R
import kotlin.math.min

@Composable
fun LoginScreen(busy: Boolean, error: String?, onLogin: (String, String) -> Unit) {
    var email by rememberSaveable { mutableStateOf("") }
    // Not saveable: that would write the password into the activity's saved state on disk.
    var password by remember { mutableStateOf("") }
    val ready = !busy && email.isNotBlank() && password.isNotEmpty()
    // In the middle where there is room, scrolling where the keyboard or large text takes it.
    BoxWithConstraints(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).systemBarsPadding().imePadding()) {
        Column(
            Modifier.verticalScroll(rememberScrollState()).heightIn(min = maxHeight).padding(24.dp),
            Arrangement.spacedBy(12.dp, Alignment.CenterVertically), Alignment.CenterHorizontally,
        ) {
            Box(Modifier.size(88.dp).clip(RoundedCornerShape(26.dp)).background(PITCH), Alignment.Center) { Sym(R.drawable.i_logo, null, 56.dp, Color.White) }
            Text("KickScout", Modifier.padding(top = 8.dp), style = MaterialTheme.typography.displaySmall)
            Text("Log in with your Kickbase account", Modifier.padding(bottom = 20.dp), color = quiet, style = MaterialTheme.typography.bodyLarge, textAlign = TextAlign.Center)
            TextField(
                email, { email = it }, Modifier.fillMaxWidth().semantics { contentType = ContentType.EmailAddress },
                label = { Text("Email") }, singleLine = true, shape = RoundedCornerShape(16.dp), colors = fieldColours(), textStyle = MaterialTheme.typography.bodyLarge,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Email, imeAction = ImeAction.Next),
            )
            TextField(
                password, { password = it }, Modifier.fillMaxWidth().semantics { contentType = ContentType.Password },
                label = { Text("Password") }, singleLine = true, visualTransformation = PasswordVisualTransformation(),
                shape = RoundedCornerShape(16.dp), colors = fieldColours(), textStyle = MaterialTheme.typography.bodyLarge,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password, imeAction = ImeAction.Go),
                keyboardActions = KeyboardActions(onGo = { if (ready) onLogin(email, password) }),
            )
            if (error != null) Problem(error)
            BigButton(if (busy) "Logging in…" else "Log in", null, Modifier.fillMaxWidth().padding(top = 8.dp), enabled = ready) { onLogin(email, password) }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Sym(R.drawable.i_lock, null, 16.dp, quiet)
                Text("Password is never stored", Modifier.weight(1f, fill = false).padding(start = 6.dp), color = quiet)
                Info(
                    "Login",
                    "Your password goes to Kickbase only and is not stored. If you normally sign in with Google or Apple, set a password first with “Forgot password” in the Kickbase app.\n\n" +
                        "KickScout is unofficial. It only bids or sells when you confirm it.",
                )
            }
        }
    }
}

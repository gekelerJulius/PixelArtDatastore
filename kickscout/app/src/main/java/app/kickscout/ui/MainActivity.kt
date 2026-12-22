package app.kickscout.ui

import android.content.Context
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.core.content.edit
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import app.kickscout.data.FileStore
import app.kickscout.data.HistoryReader
import app.kickscout.data.KeystoreSessionStore
import app.kickscout.data.KickbaseApi
import app.kickscout.data.Scout

class MainActivity : ComponentActivity() {
    private val model: ScoutViewModel by viewModels {
        viewModelFactory {
            initializer {
                val prefs = applicationContext.getSharedPreferences("settings", Context.MODE_PRIVATE)
                val api = KickbaseApi(KeystoreSessionStore(applicationContext))
                ScoutViewModel(
                    api, Scout(api), HistoryReader(api, FileStore(applicationContext.filesDir)),
                    savedLeague = { prefs.getString("league", null) },
                    saveLeague = { prefs.edit { putString("league", it) } },
                )
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            KickScoutTheme {
                App(model)
            }
        }
    }
}

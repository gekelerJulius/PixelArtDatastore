package app.kickscout.ui

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import app.kickscout.Reminder
import app.kickscout.Services

class MainActivity : ComponentActivity() {
    private val model: ScoutViewModel by viewModels {
        viewModelFactory {
            initializer {
                val services = Services.of(applicationContext)
                ScoutViewModel(services.api, services.scout, services.reader, services.cache, services, services.learner)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Not after a rotation: the page would open again after the user has closed it.
        if (savedInstanceState == null) follow(intent)
        setContent {
            KickScoutTheme {
                App(model)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        follow(intent)
    }

    private fun follow(intent: Intent) {
        intent.getStringExtra(Reminder.PLAYER)?.let(model::openWhenReady)
    }

    override fun onStart() {
        super.onStart()
        model.resumed()
    }
}

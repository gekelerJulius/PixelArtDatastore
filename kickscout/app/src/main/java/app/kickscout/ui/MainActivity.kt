package app.kickscout.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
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
        setContent {
            KickScoutTheme {
                App(model)
            }
        }
    }

    override fun onStart() {
        super.onStart()
        model.resumed()
    }
}

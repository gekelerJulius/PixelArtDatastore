package app.kickscout

import android.content.Context
import androidx.core.content.edit
import app.kickscout.data.FileStore
import app.kickscout.data.HistoryReader
import app.kickscout.data.KeystoreSessionStore
import app.kickscout.data.KickbaseApi
import app.kickscout.data.Learner
import app.kickscout.data.Scout
import app.kickscout.data.SnapshotCache
import app.kickscout.ui.Settings
import java.time.Instant

/**
 * One set for the whole process. The screen and the background check must share the api: with one
 * each, both would refresh the login on their own and one would be left with a dead token.
 */
class Services internal constructor(
    private val context: Context, val api: KickbaseApi = KickbaseApi(KeystoreSessionStore(context)),
) : Settings {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)
    private val files = FileStore(context.filesDir)
    val learner = Learner(api, files)
    val scout = Scout(api, weights = learner::weights)
    val cache = SnapshotCache(files)
    val reader = HistoryReader(api, files)

    override var league: String?
        get() = prefs.getString("league", null)
        set(value) = prefs.edit { putString("league", value) }
    override var alerts: Boolean
        get() = prefs.getBoolean("alerts", false)
        set(value) {
            prefs.edit { putBoolean("alerts", value) }
            AlertWorker.schedule(context, value)
        }
    private val auctions = Reminders(context)
    override val reminders get() = auctions.players
    override fun remind(player: String, name: String, ends: Instant?) = if (ends != null) auctions.set(player, name, ends) else auctions.cancel(player)

    /** Keys of what was already notified, so that nothing is announced twice. */
    var announced: Set<String>
        get() = prefs.getStringSet("announced", null).orEmpty().toSet()
        set(value) = prefs.edit { putStringSet("announced", value) }

    companion object {
        /** Set by tests only, to talk to a fake Kickbase. */
        @Volatile internal var instance: Services? = null
        fun of(context: Context) = instance ?: synchronized(this) {
            instance ?: Services(context.applicationContext).also { instance = it }
        }
    }
}

package app.kickscout

import android.app.AlarmManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.core.content.edit
import java.time.Duration
import java.time.Instant

/**
 * A notification shortly before an auction ends. An alarm and not a job: Android starts a job when it
 * suits the battery, which can be an hour after the auction. It needs no network and no login.
 */
class Reminder : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val player = intent.getStringExtra(PLAYER)
        // Without a player this is a restart of the phone, which forgets all alarms.
        if (player == null) return Reminders(context).restore()
        // Read first: cancelling rewrites the pending intent this one came from.
        val name = intent.getStringExtra(NAME)
        Reminders(context).cancel(player)
        notify(context, "auction:$player", "$name: ${Reminders.LEAD.toMinutes()} minutes left", "Last chance to bid.", player)
    }

    internal companion object {
        const val PLAYER = "player"
        const val NAME = "name"
    }
}

class Reminders(private val context: Context) {
    private val prefs = context.getSharedPreferences("reminders", Context.MODE_PRIVATE)
    private val alarms = context.getSystemService(AlarmManager::class.java)

    val players: Set<String> get() = prefs.all.keys.toSet()

    fun set(player: String, name: String, ends: Instant) {
        prefs.edit { putString(player, "${ends.toEpochMilli()} $name") }
        schedule(player, name, ends)
    }

    fun cancel(player: String) {
        prefs.edit { remove(player) }
        alarms.cancel(intent(player, ""))
    }

    fun clear() = players.forEach(::cancel)

    internal fun restore() = prefs.all.forEach { (player, saved) ->
        val (ends, name) = "$saved".split(' ', limit = 2)
        val at = Instant.ofEpochMilli(ends.toLong())
        if (at.isAfter(Instant.now())) schedule(player, name, at) else cancel(player)
    }

    private fun schedule(player: String, name: String, ends: Instant) {
        val at = ends.minus(LEAD).toEpochMilli()
        try {
            alarms.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, intent(player, name))
        } catch (_: SecurityException) {
            // Android 12 lets the user take exact alarms away; a few minutes late is then the best there is.
            alarms.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, intent(player, name))
        }
    }

    private fun intent(player: String, name: String) = PendingIntent.getBroadcast(
        context, player.hashCode(), Intent(context, Reminder::class.java).putExtra(Reminder.PLAYER, player).putExtra(Reminder.NAME, name),
        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )

    companion object {
        val LEAD: Duration = Duration.ofMinutes(15)
    }
}

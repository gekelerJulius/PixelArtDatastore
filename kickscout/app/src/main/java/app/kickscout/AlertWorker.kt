package app.kickscout

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.NetworkType
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import app.kickscout.data.AuthException
import app.kickscout.data.alerts
import app.kickscout.ui.MainActivity
import app.kickscout.ui.money
import java.io.IOException
import java.time.Duration
import java.time.Instant
import java.util.concurrent.TimeUnit

/** Looks at the league every two hours, if the user asked for it. It only ever reads. */
class AlertWorker(context: Context, parameters: WorkerParameters) : CoroutineWorker(context, parameters) {
    override suspend fun doWork(): Result {
        val services = Services.of(applicationContext)
        val id = services.league
        if (!services.alerts || services.api.session == null || id == null) return Result.success()
        try {
            val saved = services.cache.read(id)
            val league = saved?.league ?: services.api.leagues().find { it.id == id } ?: return Result.success()
            val previous = saved?.let(services.scout::assemble)
                // Clubs and fixtures are 90% of the requests and change little, so twice a day is enough.
                ?.takeIf { Duration.between(Instant.ofEpochMilli(it.clubs.loadedAt), Instant.now()) < Duration.ofHours(12) }
            val snapshot = services.scout.load(league, previous)
            services.cache.write(snapshot)
            val alerts = snapshot.alerts(Instant.now(), ::money)
            val told = services.announced
            alerts.filter { it.key !in told }.forEach { notify(applicationContext, it.key, it.title, it.text, it.player) }
            // Only what still holds is remembered, otherwise the set would grow for ever.
            services.announced = alerts.map { it.key }.toSet()
        } catch (_: AuthException) {
            show("login", "KickScout is logged out", "Open the app and log in to keep getting alerts.")
        } catch (_: IOException) {
            // The next round is two hours away anyway; retrying would only hurry a server in trouble.
        }
        return Result.success()
    }

    private fun show(key: String, title: String, text: String) = notify(applicationContext, key, title, text)

    companion object {
        private const val WORK = "alerts"

        fun schedule(context: Context, on: Boolean) {
            val work = WorkManager.getInstance(context)
            if (!on) {
                work.cancelUniqueWork(WORK)
                return
            }
            val request = PeriodicWorkRequestBuilder<AlertWorker>(2, TimeUnit.HOURS)
                .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build()).build()
            work.enqueueUniquePeriodicWork(WORK, ExistingPeriodicWorkPolicy.UPDATE, request)
        }
    }
}

private const val CHANNEL = "alerts"

/** Tapping it opens the app, on [player]'s page if there is one. */
internal fun notify(context: Context, key: String, title: String, text: String, player: String? = null) {
    if (Build.VERSION.SDK_INT >= 33 &&
        ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
    ) return
    val manager = NotificationManagerCompat.from(context)
    manager.createNotificationChannel(NotificationChannel(CHANNEL, "Offers, deadlines and players", NotificationManager.IMPORTANCE_DEFAULT))
    val open = PendingIntent.getActivity(
        context, player.hashCode(),
        Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP).putExtra(Reminder.PLAYER, player),
        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )
    manager.notify(
        key, 1,
        NotificationCompat.Builder(context, CHANNEL).setSmallIcon(R.drawable.ic_alert).setContentTitle(title).setContentText(text)
            .setStyle(NotificationCompat.BigTextStyle().bigText(text)).setContentIntent(open).setAutoCancel(true).build(),
    )
}

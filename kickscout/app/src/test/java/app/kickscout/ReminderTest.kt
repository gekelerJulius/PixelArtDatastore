package app.kickscout

import android.Manifest
import android.app.AlarmManager
import android.app.Application
import android.app.NotificationManager
import android.content.Intent
import androidx.test.core.app.ApplicationProvider
import app.kickscout.data.ManagerTransferDto
import app.kickscout.data.deals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.time.Instant

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class ReminderTest {
    private val context = ApplicationProvider.getApplicationContext<Application>()
    private val alarms = shadowOf(context.getSystemService(AlarmManager::class.java))
    private val reminders = Reminders(context)
    private val end = Instant.ofEpochMilli(Instant.now().plusSeconds(7200).toEpochMilli())
    private val lead = 15 * 60 * 1000L

    @Test fun ringsAQuarterOfAnHourBeforeTheEnd() {
        shadowOf(context).grantPermissions(Manifest.permission.POST_NOTIFICATIONS)
        reminders.set("7", "Max Voss", end)
        reminders.set("8", "Tim Hahn", end)
        assertEquals(listOf(end.toEpochMilli() - lead, end.toEpochMilli() - lead), alarms.scheduledAlarms.map { it.triggerAtMs })
        val intent = shadowOf(alarms.scheduledAlarms.first { shadowOf(it.operation).savedIntent.getStringExtra(Reminder.PLAYER) == "7" }.operation).savedIntent
        Reminder().onReceive(context, intent)
        val shown = shadowOf(context.getSystemService(NotificationManager::class.java)).allNotifications.map { "${it.extras.getCharSequence("android.title")}" }
        assertEquals(listOf("Max Voss: 15 minutes left"), shown)
        assertEquals(setOf("8"), reminders.players)
        reminders.cancel("8")
        assertTrue(reminders.players.isEmpty())
        assertEquals(0, alarms.scheduledAlarms.size)
    }

    @Test fun survivesARestartOfThePhone() {
        reminders.set("7", "Max Voss", end)
        reminders.set("8", "Tim Hahn", Instant.now().minusSeconds(60))
        alarms.scheduledAlarms.toList().forEach { context.getSystemService(AlarmManager::class.java).cancel(it.operation!!) }
        assertEquals(0, alarms.scheduledAlarms.size)
        Reminder().onReceive(context, Intent(Intent.ACTION_BOOT_COMPLETED))
        assertEquals(listOf(end.toEpochMilli() - lead), alarms.scheduledAlarms.map { it.triggerAtMs })
        assertEquals("the one that is over is forgotten", setOf("7"), reminders.players)
    }

    @Test fun aSaleBelongsToTheLastPurchase() {
        fun t(player: String, type: Int, price: Long, day: Int) = ManagerTransferDto(player, type, price, "2025-09-%02dT10:00:00Z".format(day))
        val found = deals(listOf(t("1", 2, 90, 9), t("1", 1, 70, 8), t("2", 2, 50, 5), t("1", 2, 120, 4), t("1", 1, 100, 2)))
        assertEquals("newest first, and the drafted player 2 has no price", listOf(20L, 20L), found.map { it.profit })
        assertEquals(listOf(90L, 120L), found.map { it.sold })
    }
}

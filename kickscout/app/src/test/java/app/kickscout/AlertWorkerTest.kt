package app.kickscout

import android.Manifest
import android.app.Application
import android.app.NotificationManager
import androidx.test.core.app.ApplicationProvider
import androidx.work.ListenableWorker
import androidx.work.testing.TestListenableWorkerBuilder
import androidx.work.testing.WorkManagerTestInitHelper
import app.kickscout.data.Session
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class AlertWorkerTest {
    private val context = ApplicationProvider.getApplicationContext<Application>()
    private val fake = FakeKickbase()
    private val shown get() = shadowOf(context.getSystemService(NotificationManager::class.java)).allNotifications
        .map { "${it.extras.getCharSequence("android.title")}" }

    @Before fun start() {
        fake.server.start()
        WorkManagerTestInitHelper.initializeTestWorkManager(context)
        shadowOf(context).grantPermissions(Manifest.permission.POST_NOTIFICATIONS)
        Services.instance = Services(context, fake.api(MemoryStore(Session("t1", "r1", "42")))).apply { league = "77"; alerts = true }
    }
    @After fun stop() {
        Services.instance = null
        fake.server.close()
    }

    private fun check() = runBlocking {
        assertEquals(ListenableWorker.Result.success(), TestListenableWorkerBuilder<AlertWorker>(context).build().doWork())
    }

    @Test fun announcesAnOfferOnceAndChangesNothing() {
        check()
        assertEquals(1, shown.count { "offered for" in it })
        assertTrue("$shown", shown.any { "is on the market" in it })
        context.getSystemService(NotificationManager::class.java).cancelAll()
        fake.requests.clear()
        check()
        assertEquals(emptyList<String>(), shown)
        assertTrue("the second check is cheap: ${fake.requests}", fake.requests.size < 8)
        assertEquals(0, fake.writes.size)
    }

    @Test fun switchedOffMeansNoRequests() {
        Services.instance!!.alerts = false
        check()
        assertEquals(0, fake.requests.size)
    }

    @Test fun aLostLoginIsSaidAndAnOutageIsNot() {
        fake.broken = Regex(".")
        check()
        assertEquals(emptyList<String>(), shown)
        fake.broken = null
        fake.validToken = "none"; fake.refreshable = false
        check()
        assertEquals(listOf("KickScout is logged out"), shown)
    }
}

package app.kickscout.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import java.io.IOException

/** The last refresh of each league, kept on the phone until the user logs out. */
class SnapshotCache(private val store: TextStore) {
    private val json = Json { ignoreUnknownKeys = true }

    suspend fun read(league: String): Saved? = withContext(Dispatchers.IO) {
        try {
            store.read(name(league))?.let { json.decodeFromString(Saved.serializer(), it) }
        } catch (_: SerializationException) {
            null // From another version of the app.
        }
    }

    suspend fun write(snapshot: Snapshot) = withContext(Dispatchers.IO) {
        try {
            store.write(name(snapshot.league.id), json.encodeToString(Saved.serializer(), snapshot.saved))
        } catch (_: IOException) {
            // A full disk costs the quick start next time, nothing else.
        }
    }

    fun forget(leagues: List<String>) = leagues.forEach { store.delete(name(it)) }

    private fun name(league: String) = "snapshot-$league.json"
}
